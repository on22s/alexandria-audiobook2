from json_depth import STATE_MAX_JSON_DEPTH, is_json_depth_exceeded, SCRIPT_MAX_JSON_DEPTH, loads_bounded
from book_state_transaction import ensure_saved_book_state
from chunk_status_journal import get_chunk_status_journal_path
from generation_checkpoint_shards import get_generation_checkpoint_artifacts
import hashlib
import json
import asyncio
import logging
import os
import shutil
import uuid
import contextlib
from pathlib import Path
from book_state_transaction import (ExportTransactionError, allow_damaged_export_records,
                                    ensure_book_state, apply_book_state_locked,
                                    get_book_operation_token, get_book_snapshot,
                                    BookTransactionError, raise_if_saved_book_journal_invalid,
                                    BookJournalMigrationRequired,
                                    BookJournalPublicationUncertain, BookExchangeDiverged)
from publication_source import (get_publication_source_path, get_publication_source_capture,
                                get_saved_publication_source_bytes)

from core import ScriptJSONRoute
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core import (
    AUDIOBOOK_PATH,
    CHUNKS_PATH,
    DATA_DIR,
    M4B_PATH,
    SCRIPT_PATH,
    SCRIPTS_DIR,
    UPLOADS_DIR,
    VOICE_CONFIG_PATH,
    _get_saved_book_id,
    _gpu_lock, ensure_book_switch_allowed, ensure_saved_book_destination_available,
    _require_safe_filename,
    _saved_book_meta_path,
    get_active_book_id,
    process_state, is_task_running,
)
from project import CHAPTER_EXPORT_DIR
from project_scope_exports import (PUBLICATIONS_FILE,
                                   get_compacted_publication_receipts, get_export_record_fault,
                                   get_scope_export_inventory, get_waiting_export_fault, read_book_state_bounded,
                                   read_publication_receipts, write_publication_ledger)
from translated_edition import PROPOSALS_DIR as TRANSLATION_PROPOSALS_DIR
from review_script import _checkpoint_path, clear_checkpoint
from link_check import is_link_or_junction
from completed_review_receipt import get_review_receipt_path
from generate_script import get_generation_checkpoint_path, get_generation_quality_path
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path
from script_preflight import audit_script
from script_repair import build_deterministic_repair
from script_selection_binding import (BINDING_NAME, MAX_BINDING_BYTES,
    capture_generation_selection, check_binding_source, parse_script_binding,
    make_script_selection_binding, saved_binding_matches, updated_saved_binding,
    _read_selection_state, saved_script_is_active_source, is_script_selection_pending,
    carry_scope_cut_evidence)
from editor_poll_snapshot import get_snapshot_digest
from completed_review_receipt import get_review_entries_fingerprint
from speaker_repair import apply_speaker_selections, build_speaker_review
from content_repair import apply_content_selections, build_content_review
from json_metadata import safe_load_json
from utils import (atomic_json_write, backup_file_with_timestamp, file_lock,
                   get_timestamped_backup_path, is_generic_speaker,
                   secure_filename)
from sound_design_registry import (ACTIVE_CUES, get_saved_sound_design_path,
                                   MAX_REGISTRY_BYTES)
from direct_path_admission import is_plain_path
from project_scope_files import capture_scope_file, MAX_SCOPE_METADATA_BYTES, MAX_SCRIPT_BYTES
from collection_overview import MAX_OVERVIEW_BOOKS
from voice_storage import raise_book_fault, raise_book_record_fault, translate_voice_storage_errors
from speech_numbers import STATE_KEY as DATE_ORDER_KEY, DATE_ORDER_CHOICES
from bracket_roles import (BRACKET_ROLES_KEY, MODEL_SYSTEM_KEY, SCRIPT_BRACKET_CHOICE_KEY,
                           get_book_bracket_roles, get_bracket_choice_fields,
                           get_script_bracket_choice, is_model_system_allowed)
from sound_design_renditions import (ACTIVE_RENDITIONS, get_saved_sound_renditions_path,
                                     capture_sound_design_companions, MAX_RENDITION_BYTES)


logger = logging.getLogger("AlexandriaUI")
router = APIRouter(route_class=ScriptJSONRoute)
_DEFAULT_GET_SAVED_BOOK_ID = _get_saved_book_id


def _capture_saved_book_metadata(safe_name: str):
    """Capture and validate saved book metadata once without links or FIFO hangs."""
    meta_path = _saved_book_meta_path(safe_name)
    try:
        _, meta_raw = capture_scope_file(
            os.path.dirname(meta_path), os.path.basename(meta_path),
            limit=MAX_SCOPE_METADATA_BYTES, include_bytes=True,
        )
        if meta_raw is not None:
            raw_value = safe_load_json(meta_path, max_depth=SCRIPT_MAX_JSON_DEPTH, default=None, content=meta_raw, raise_on_recursion=True)
            metadata = raw_value if isinstance(raw_value, dict) else {}
        else:
            metadata = {}
        bracket_roles = get_book_bracket_roles(metadata)
        model_system = is_model_system_allowed(metadata)
    except (OSError, ValueError, RecursionError):
        _refuse_inspection('The saved book metadata requires inspection; existing files were preserved.')
    return metadata, bracket_roles, model_system


def _get_saved_book_companions(path):
    """Every known saved-book companion, including older checkpoint names."""
    stem = os.path.splitext(path)[0]
    return list(dict.fromkeys([
        stem + ".voice_config.json", stem + ".meta.json",
        get_saved_sound_design_path(path), get_saved_sound_renditions_path(path),
        get_publication_source_path(path),
        stem + '.selection_binding.json',
        get_review_receipt_path(path),
        *get_generation_checkpoint_artifacts(_checkpoint_path(path)),
        *get_generation_checkpoint_artifacts(get_generation_checkpoint_path(path)),
        get_generation_quality_path(path),
        *get_generation_checkpoint_artifacts(three_pass_checkpoint_path(path)),
        three_pass_manifest_path(path), path + ".checkpoint.jsonl",
        *get_generation_checkpoint_artifacts(stem + ".generation_checkpoint.json"),
        *get_generation_checkpoint_artifacts(stem + ".threepass_checkpoint.json"),
        *get_generation_checkpoint_artifacts(stem + ".review_checkpoint.json"),
        *[stem + suffix for suffix in (
            ".generation_checkpoint.json", ".generation_quality.json",
            ".threepass_checkpoint.json", ".threepass_manifest.json", ".checkpoint.jsonl")]]))


def _is_saved_book_filename(filename):
    companion_suffixes = tuple(os.path.basename(path)[len("book"):]
                               for path in _get_saved_book_companions("book.json")
                               if not os.path.basename(path).startswith('.'))
    return (filename.endswith(".json") and not filename.startswith(".")
            and not filename.endswith(companion_suffixes))


def _require_saved_book_name(name):
    safe = _require_safe_filename(name, "Invalid script name.")
    if safe != name or not _is_saved_book_filename(safe + ".json"):
        raise HTTPException(status_code=400, detail="Invalid or reserved script name.")
    return safe


def _capture_sound_companions(root, cue_relative, rendition_relative, book_id):
    try:
        return capture_sound_design_companions(root, cue_relative, rendition_relative,
                                               expected_book_id=book_id)
    except (OSError, ValueError):
        raise HTTPException(status_code=409, detail=(
            'Sound-design metadata requires inspection; existing book files were preserved.')) from None


def _validate_sound_destination(root, relative, *, limit):
    # Save may intentionally overwrite stale/corrupt content, but its existing
    # destination must still be a bounded, owned regular metadata file.
    try:
        capture_scope_file(root, relative, limit=limit)
    except (OSError, ValueError):
        raise HTTPException(status_code=409, detail=(
            'Sound-design destination requires inspection; existing book files were preserved.')) from None


def _raise_publication_book_fault(error):
    """Map a dedicated journal outcome, preserving storage/contention contracts."""
    journal_error = error
    if type(error) is ValueError and isinstance(error.__cause__, BookExchangeDiverged):
        # A rollback refusal can wrap the original exchange outcome.
        journal_error = error.__cause__
    if isinstance(journal_error, (BookTransactionError, BookJournalMigrationRequired,
                                  BookJournalPublicationUncertain, BookExchangeDiverged)):
        raise_book_fault(journal_error)
    raise error


CONTENT_REPAIR_LOCK_TIMEOUT = 1.0


@contextlib.contextmanager
def _saved_mutation_admission(timeout=0.25):
    """Book locks then the task mutex: never wait on a journal under the GPU lock."""
    with contextlib.ExitStack() as admission:
        try:
            with translate_voice_storage_errors(book=True):
                admission.enter_context(ensure_book_state(DATA_DIR, timeout=timeout))
                admission.enter_context(ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR, timeout=timeout))
                admission.enter_context(_gpu_lock)
        except (ValueError, OSError, RecursionError) as error:
            raise_book_fault(error)
            raise HTTPException(status_code=409, detail='Book is busy; try again.') from error
        yield


def _discard_another_book_proposals():
    """Remove a different book's translation proposals after a committed load.

    Best effort by design: proposals are optional review artifacts, are saved
    under the book's id, and ``translated_edition.get_proposal`` refuses one
    whose id is not the active book. A removal failure therefore must never
    turn an already-committed book load into an error; it is logged instead.
    """
    path = os.path.join(DATA_DIR, TRANSLATION_PROPOSALS_DIR)
    try:
        if is_link_or_junction(path) or os.path.isfile(path):
            os.unlink(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)
    except OSError as error:
        logger.warning(
            f"Could not remove another book's translation proposals: {error}")


def _require_saved_book_idle():
    busy = [name for name in ("script", "review", "persona", "nicknames",
                             "batch_script", "batch_review")
            if is_task_running(name, process_state)]
    if busy:
        raise HTTPException(status_code=409, detail=(
            "Cannot change saved books while these tasks are running: " + ", ".join(busy)))


def _build_saved_scripts_list():
    """List all saved scripts in the scripts/ directory.

    Uses a whitelist approach: only includes .json files that do NOT end with
    any known companion/internal suffix (voice_config, metadata, checkpoint, etc.).
    """
    scripts = []
    for f in os.listdir(SCRIPTS_DIR):
        if not _is_saved_book_filename(f):
            continue
        name = f[:-5]  # strip .json
        filepath = os.path.join(SCRIPTS_DIR, f)
        companion = os.path.join(SCRIPTS_DIR, f"{name}.voice_config.json")
        try:
            created = os.path.getmtime(filepath)
        except OSError:
            # File vanished between listdir and stat (concurrent delete) - skip it.
            continue
        scripts.append({
            "name": name,
            "created": created,
            "has_voice_config": os.path.exists(companion)
        })
    scripts.sort(key=lambda x: x["created"], reverse=True)
    return scripts


def _list_saved_scripts_sync():
    try:
        with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR, recover=False):
            return _build_saved_scripts_list()
    except (OSError, ValueError, TypeError) as error:
        raise_if_saved_book_journal_invalid(SCRIPTS_DIR)
        raise HTTPException(status_code=409, detail=(
            "Saved books could not be read. Complete any pending library recovery "
            "before refreshing the list. No recovery was attempted.")) from error


@router.get("/api/scripts", operation_id="list_saved_scripts")
async def list_saved_scripts():
    """List saved scripts without blocking the FastAPI event loop on disk I/O."""
    return await asyncio.to_thread(_list_saved_scripts_sync)

def _get_export_record_notice(*, recover):
    """-> files and reason of a stopped export whose record is still there after a try to settle it, or None (#3958).

    The caller holds the book. This reads only the records, so Workspace can
    name one even if it can't read the book itself."""
    fault = get_export_record_fault(DATA_DIR, recover=recover)
    waiting = get_waiting_export_fault(DATA_DIR)  # It names each record that is left, also one beside a damaged one.
    if waiting is None:
        return None
    if isinstance(fault, ExportTransactionError):
        reason = fault.reason
    else:  # Any other fault: the system refused the record itself, for example because another program holds it open.
        reason = waiting.reason if fault is None else "folder"
    return {"files": list(waiting.files), "reason": reason}


def _get_book_workspace_sync():
    from book_workspace import get_book_workspace
    from routers.voices import get_voice_rows
    from core import project_manager

    try:
        with ensure_book_state(DATA_DIR, recover=False):
            # A stopped export: finish it now, or say why the book can't be changed (#3958).
            export_record = _get_export_record_notice(recover=True)
            workspace = get_book_workspace(DATA_DIR, {"MP3": AUDIOBOOK_PATH, "M4B": M4B_PATH},
                                          get_voice_rows, project_manager.get_chunk_audio_path, export_states=process_state)
            workspace["collection_overview_limit"] = MAX_OVERVIEW_BOOKS
            if export_record is not None:
                workspace["export_record"] = export_record
            return workspace
    except (OSError, ValueError, TypeError, RecursionError, AttributeError, KeyError) as error:
        logger.warning("Book workspace inputs could not be read: %s: %s", type(error).__name__, str(error)[:240])
        raise HTTPException(status_code=409, detail=(
            "Book workspace could not read the saved book. Complete any pending book recovery "
            "or inspect the script and voice settings. No recovery was attempted. "
            "No new chunks or audio were generated.")) from error


@router.get("/api/workspace")
async def get_book_workspace_status():
    """Summarize selected-book progress without initializing chunks or generating audio."""
    return await asyncio.to_thread(_get_book_workspace_sync)


def _get_book_recovery_sync():
    from book_state_recovery import get_book_recovery_summary
    try:
        summary = get_book_recovery_summary(DATA_DIR)
    except (OSError, ValueError) as error:
        logger.warning("Book recovery state could not be read: %s: %s", type(error).__name__, str(error)[:240])
        raise HTTPException(status_code=409, detail=(
            "Book recovery state could not be read. Run python app/book_state_recovery.py inspect "
            "to see why. Nothing was changed.")) from error
    try:
        # Workspace asks here after it could not read the book, so this must not need the book (#3958).
        with ensure_book_state(DATA_DIR, timeout=1, recover=False):
            summary["export_record"] = _get_export_record_notice(recover=False)
    except (OSError, ValueError):  # A stopped change of the book is named first, and a busy book is no fault.
        summary["export_record"] = None
    return summary


@router.get("/api/book/recovery")
async def get_book_recovery_status():
    """Read-only: an interrupted book switch, set-aside evidence, and the commands that help (#1660)."""
    return await asyncio.to_thread(_get_book_recovery_sync)


class CollectionOverviewRequest(BaseModel):
    names: list[str] = Field(default_factory=list, max_length=MAX_OVERVIEW_BOOKS)


def _active_byte_hashes():
    """Exact DATA_DIR script/voice byte hashes for active fencing."""
    try:
        script_info, _ = capture_scope_file(DATA_DIR, 'annotated_script.json',
                                            limit=MAX_SCRIPT_BYTES, include_bytes=False)
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise ValueError('Active script identity requires inspection') from error
    script_hash = script_info.get('sha256') if script_info.get('exists') else None
    if script_info.get('exists') and not isinstance(script_hash, str):
        raise ValueError('Active script identity requires inspection')
    try:
        voice_info, _ = capture_scope_file(DATA_DIR, 'voice_config.json',
                                          limit=MAX_SCRIPT_BYTES, include_bytes=False)
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise ValueError('Active voices identity requires inspection') from error
    voice_hash = voice_info.get('sha256') if voice_info.get('exists') else None
    if voice_info.get('exists') and not isinstance(voice_hash, str):
        raise ValueError('Active voices identity requires inspection')
    # None with a missing file must still fence against a present saved
    # copy; old direct callers pass None for "not supplied".
    return script_hash, voice_hash


def _capture_active_facts(safe_names):
    """Active workspace + hashes; a failing active read never aborts the rows.

    Returns (workspace, saved_name, script_sha, voice_sha). Uses the fenced
    component digests already captured by the workspace (efficiency-4)
    and only falls back to a separate fenced capture when the revision
    was unavailable.
    """
    from book_workspace import get_book_workspace
    from routers.voices import get_voice_rows
    from core import project_manager
    for safe in safe_names:
        if not saved_script_is_active_source(DATA_DIR, os.path.join(SCRIPTS_DIR, f"{safe}.json")):
            continue
        try:
            workspace = get_book_workspace(DATA_DIR, {"MP3": AUDIOBOOK_PATH, "M4B": M4B_PATH},
                                          get_voice_rows, project_manager.get_chunk_audio_path,
                                          export_states=process_state, include_input_revision=True)
        except (OSError, ValueError, TypeError, RecursionError, AttributeError, KeyError) as error:
            logger.warning("Collection overview active book %s could not be read: %s: %s",
                           safe, type(error).__name__, str(error)[:240])
            return None, safe, None, None
        input_hashes = (workspace.get('export_review') or {}).get('input_hashes') or {}
        script_sha, voice_sha = input_hashes.get('script'), input_hashes.get('voice')
        if not isinstance(script_sha, str) or (voice_sha is not None and not isinstance(voice_sha, str)):
            try:
                script_sha, voice_sha = _active_byte_hashes()
            except (OSError, ValueError, TypeError, RecursionError) as error:
                logger.warning("Collection overview active book %s identity requires inspection: %s: %s",
                               safe, type(error).__name__, str(error)[:240])
                return None, safe, None, None
        return workspace, safe, script_sha, voice_sha
    return None, None, None, None


def _get_collection_overview_sync(names):
    """Read-only projection for explicitly selected saved books.

    Never switches the active book, starts inference, changes settings,
    approves review or publishes output. The active book's workspace facts
    are attached only to the row that is the active source.
    """
    from collection_overview import get_collection_overview
    from routers.voices import get_voice_rows
    safe_names = []
    for name in names:
        safe = _require_saved_book_name(name)
        if safe not in safe_names:
            safe_names.append(safe)
    try:
        # The active (DATA_DIR) lock is held only while the bounded active
        # facts are captured; the per-book saved scan then runs under the
        # saved-book lock alone so inactive rows never queue behind it
        # (efficiency-7). Both admissions are recover=False throughout.
        with (allow_damaged_export_records(), ensure_book_state(DATA_DIR, recover=False),
              ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR, recover=False)):
            active_workspace, active_saved_name, active_script_sha256, active_voice_sha256 = \
                _capture_active_facts(safe_names)
        with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR, recover=False):
            return get_collection_overview(SCRIPTS_DIR, safe_names, get_voice_rows,
                                           active_workspace=active_workspace,
                                           active_saved_name=active_saved_name,
                                           active_script_sha256=active_script_sha256,
                                           active_voice_sha256=active_voice_sha256)
    except (OSError, ValueError, TypeError, RecursionError, AttributeError, KeyError) as error:
        logger.warning("Collection overview could not be read: %s: %s",
                       type(error).__name__, str(error)[:240])
        raise HTTPException(status_code=409, detail=(
            "Collection overview could not read the selected saved books. "
            "No book was switched and no work was started.")) from error


@router.post("/api/collection/overview")
async def get_collection_overview_status(request: CollectionOverviewRequest):
    """Project script/review/voice/render/export state for selected saved books."""
    return await asyncio.to_thread(_get_collection_overview_sync, request.names)


class ScriptSaveRequest(BaseModel):
    name: str
    expected_book_token: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

def validate_book_json_bytes(raw, expected_type, status_code, label):
    """Refuse corrupt stored JSON before a book transaction publishes anything."""
    try:
        limit = SCRIPT_MAX_JSON_DEPTH if expected_type is list else STATE_MAX_JSON_DEPTH
        value = loads_bounded(raw, max_depth=limit)
    except (ValueError, RecursionError) as error:
        raise HTTPException(status_code=status_code,
                            detail=f"{label} contains malformed JSON; repair the file before continuing.") from error
    if not isinstance(value, expected_type):
        shape = "an entry list" if expected_type is list else "an object"
        raise HTTPException(status_code=status_code, detail=f"{label} must contain {shape}.")
    return value


def _saved_repair_binding(path, old_bytes, new_bytes):
    """Carry an existing, verified saved binding across an admitted repair."""
    companion = os.path.splitext(path)[0] + '.selection_binding.json'
    try:
        _, raw = capture_scope_file(SCRIPTS_DIR, os.path.basename(companion),
                                    limit=MAX_BINDING_BYTES, include_bytes=True)
        if raw is None and saved_script_is_active_source(DATA_DIR, path):
            _, active_binding = capture_scope_file(DATA_DIR, BINDING_NAME,
                                                    limit=MAX_BINDING_BYTES, include_bytes=True)
            state = _read_selection_state(DATA_DIR, required=False)
            if active_binding is not None or state.get('script_binding_required') is True:
                raise ValueError('Active saved-script binding is missing')
        return updated_saved_binding(raw, old_bytes, new_bytes)
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise HTTPException(status_code=409, detail='Saved script identity requires inspection; repair was not applied.') from error


def _get_normalization_meta_replacement(path, new_script_bytes):
    """Refresh a rewritten saved script's ``.meta.json`` records (Rule 15).

    The companion keeps the book's other metadata; only the shared
    normalization fields are rebound to the new script bytes. A companion that
    is absent or cannot be parsed leaves no replacement (the read path already
    fails closed on it), so the repair itself is not blocked. The refresh
    reports read and parse failures through its return value and log, so this
    repair path and the saved-review path call it the same way.
    """
    from readalong_export import get_refreshed_saved_script_metadata
    meta_bytes = get_refreshed_saved_script_metadata(path, new_script_bytes)
    if meta_bytes is None:
        return {}
    return {os.path.splitext(os.path.basename(path))[0] + ".meta.json": meta_bytes}


def _publish_saved_repair(path, entries):
    if saved_script_is_active_source(DATA_DIR, path):
        raise HTTPException(status_code=409, detail=(
            'This saved book is currently loaded; switch books before repairing it.'))
    try:
        _, old = capture_scope_file(SCRIPTS_DIR, os.path.basename(path),
                                    limit=MAX_SCRIPT_BYTES, include_bytes=True)
        if old is None:
            raise ValueError('Saved script disappeared')
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=409, detail=(
            'Saved script identity requires inspection; repair was not applied.')) from error
    new = json.dumps(entries, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    binding = _saved_repair_binding(path, old, new)
    backup = get_timestamped_backup_path(path)
    if os.path.lexists(backup):
        raise HTTPException(status_code=409, detail='Repair backup already exists; retry the repair.')
    replacements = {os.path.basename(path):new, os.path.basename(backup):old}
    replacements.update(_get_normalization_meta_replacement(path, new))
    if binding is not None:
        replacements[os.path.basename(os.path.splitext(path)[0] + '.selection_binding.json')] = binding
    apply_book_state_locked(SCRIPTS_DIR, replacements, [])
    return backup


def _published_run_strip_front_matter(active_state, source_path):
    """The published run's recorded preparation choice, or None.

    Admission writes script_generation_options before a run and cancellation
    never reverts them, so state alone can describe a run that never published.
    The run-spec receipt is accepted only when it is the attempt that published
    the script; otherwise nothing is recorded and the comparison tries both.
    """
    import run_spec_receipt
    from script_selection_binding import _path_digest
    if not isinstance(active_state, dict):
        return None
    run_id = active_state.get('script_generation_published_run_id')
    if not isinstance(run_id, str) or not run_id:
        return None
    try:
        receipt = run_spec_receipt.load_receipt(DATA_DIR)
        if (not isinstance(receipt, dict) or receipt.get('run_id') != run_id
                or receipt.get('sha256') != active_state.get(run_spec_receipt.STATE_DIGEST)
                or receipt.get('source_path_sha256') != _path_digest(source_path)):
            return None
    except (OSError, ValueError):
        return None
    options = receipt.get('options')
    if isinstance(options, dict) and type(options.get('strip_front_matter')) is bool:
        return options['strip_front_matter']
    return None


def _saved_book_strip_front_matter(active_state, script_bytes, source_path):
    """Capture the book's own strip_front_matter policy for .meta.json."""
    from literal_policy import get_literal_policy
    try:
        entries = loads_bounded(script_bytes, max_depth=SCRIPT_MAX_JSON_DEPTH)
        policy = get_literal_policy(entries)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        entries, policy = None, None
    if isinstance(policy, dict) and type(policy.get('strip_front_matter')) is bool:
        return policy['strip_front_matter']
    if not isinstance(source_path, str) or not source_path:
        return None
    if Path(source_path).suffix.lower() == '.json':
        # Carry the loaded saved book's recorded preparation choice across Save
        # As without borrowing unrelated active-run script_generation_options.
        # A book saved before the choice was recorded derives it from the
        # script being saved, so re-saving records the preparation it matched.
        try:
            from script_selection_binding import validate_saved_book_member
            _, _, _, member_name = validate_saved_book_member(
                DATA_DIR, source_path, saved_books_root=SCRIPTS_DIR)
            _, raw_meta = capture_scope_file(
                SCRIPTS_DIR, f'{Path(member_name).stem}.meta.json',
                limit=MAX_SCOPE_METADATA_BYTES, include_bytes=True)
            if raw_meta is not None:
                loaded_meta = loads_bounded(raw_meta, max_depth=SCRIPT_MAX_JSON_DEPTH)
                if isinstance(loaded_meta, dict) and type(loaded_meta.get('strip_front_matter')) is bool:
                    return loaded_meta['strip_front_matter']
        except (OSError, ValueError, TypeError, RecursionError):
            return None
        if entries is None:
            return None
        from merge_integrity import get_saved_book_strip_front_matter
        return get_saved_book_strip_front_matter(DATA_DIR, source_path, entries)
    return _published_run_strip_front_matter(active_state, source_path)


def _save_script_sync(request):
    safe_name = _require_saved_book_name(request.name)
    dest = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
    with ensure_saved_book_destination_available(dest), ensure_book_state(DATA_DIR), ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR), contextlib.ExitStack() as locks:
        for path in (dest, SCRIPT_PATH, VOICE_CONFIG_PATH, os.path.join(DATA_DIR, BINDING_NAME),
                     get_review_receipt_path(SCRIPT_PATH),
                     *_get_saved_book_companions(dest)):
            locks.enter_context(file_lock(path))
        if not os.path.isfile(SCRIPT_PATH):
            raise HTTPException(status_code=404, detail="No annotated script to save. Generate a script first.")
        try:
            _, script_bytes = capture_scope_file(DATA_DIR, os.path.relpath(SCRIPT_PATH, DATA_DIR),
                                                 limit=MAX_SCRIPT_BYTES, include_bytes=True)
            if script_bytes is None:
                raise ValueError('Active script disappeared during save')
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=409, detail=(
                'Active script requires inspection; existing files were preserved.')) from error
        active_entries = validate_book_json_bytes(script_bytes, list, 422, "Active script")
        try:
            active_state = _read_selection_state(DATA_DIR, required=False)
            bracket_roles, model_system = get_script_bracket_choice(active_state)
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise HTTPException(status_code=409, detail=(
                'Book state requires inspection; existing files were preserved.')) from error
        if request.expected_book_token is not None:
            if get_book_operation_token(DATA_DIR, state=active_state) != request.expected_book_token:
                raise HTTPException(status_code=409, detail="Active book changed; reopen Save Current before saving")
        if not isinstance(active_state, dict) or is_script_selection_pending(active_state):
            raise HTTPException(status_code=409, detail=(
                'The selected source does not yet have a published script. '
                'Finish generation or load a saved script before saving.'))
        try:
            _, binding_raw = capture_scope_file(DATA_DIR, BINDING_NAME,
                                               limit=MAX_BINDING_BYTES, include_bytes=True)
            if ('script_binding_required' in active_state
                    and type(active_state['script_binding_required']) is not bool):
                raise ValueError('Invalid script binding requirement')
            if binding_raw is None and active_state.get('script_binding_required') is True:
                raise ValueError('Required script binding is missing')
            if binding_raw is not None:
                selected = capture_generation_selection(DATA_DIR, active_state.get('input_file_path'))
                published_script_hash = check_binding_source(binding_raw, selected['book_token'],
                    selected['source_sha256'], source_path=selected['source_path'])
                if hashlib.sha256(script_bytes).hexdigest() != published_script_hash:
                    raise ValueError('Changed script has no verified edit provenance')
                if parse_script_binding(binding_raw)['published_entries_sha256'] != get_review_entries_fingerprint(active_entries):
                    raise ValueError('Script binding entry fingerprint is inconsistent')
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise HTTPException(status_code=409, detail=(
                'The selected source or script identity changed; existing files were preserved.')) from error
        book_id = get_active_book_id(state=active_state) or safe_name
        cue_bytes, rendition_bytes = _capture_sound_companions(DATA_DIR, ACTIVE_CUES, ACTIVE_RENDITIONS, book_id)
        _validate_sound_destination(SCRIPTS_DIR, os.path.basename(get_saved_sound_design_path(dest)), limit=MAX_REGISTRY_BYTES)
        _validate_sound_destination(SCRIPTS_DIR, os.path.basename(get_saved_sound_renditions_path(dest)), limit=MAX_RENDITION_BYTES)
        meta = {"book_id": book_id}
        if isinstance(active_state, dict) and active_state.get(DATE_ORDER_KEY) in DATE_ORDER_CHOICES:
            meta[DATE_ORDER_KEY] = active_state[DATE_ORDER_KEY]
        # The script's own bracket choice travels with it (#2808), not a later
        # change in Setup (#3403); absent means narration.
        if bracket_roles:
            meta[BRACKET_ROLES_KEY] = bracket_roles
        if model_system:
            meta[MODEL_SYSTEM_KEY] = True
        strip_front_matter = _saved_book_strip_front_matter(
            active_state, script_bytes, active_state.get('input_file_path'))
        if strip_front_matter is not None:
            meta['strip_front_matter'] = strip_front_matter
        from readalong_export import (get_recorded_source_normalizations,
                                      get_saved_script_normalization_metadata)
        meta.update(get_saved_script_normalization_metadata(
            get_recorded_source_normalizations(
                SCRIPT_PATH, active_state.get('input_file_path'),
                strip_front_matter=strip_front_matter),
            script_bytes))
        replacements = {os.path.basename(dest): script_bytes,
            f"{safe_name}.meta.json": json.dumps(meta).encode("utf-8")}
        if binding_raw is not None:
            replacements[f'{safe_name}.selection_binding.json'] = binding_raw
        if cue_bytes is not None:
            replacements[os.path.basename(get_saved_sound_design_path(dest))] = cue_bytes
        if rendition_bytes is not None:
            replacements[os.path.basename(get_saved_sound_renditions_path(dest))] = rendition_bytes
        try:
            publication = get_saved_publication_source_bytes(active_state.get('input_file_path'), script_bytes)
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=409, detail=f'Publication provenance cannot be saved: {error}') from error
        if publication is not None:
            replacements[os.path.basename(get_publication_source_path(dest))] = publication
        voice_name = f"{safe_name}.voice_config.json"
        if os.path.lexists(VOICE_CONFIG_PATH):
            try:
                _, voice_bytes = capture_scope_file(
                    DATA_DIR, os.path.relpath(VOICE_CONFIG_PATH, DATA_DIR),
                    limit=MAX_SCRIPT_BYTES, include_bytes=True)
                if voice_bytes is None:
                    raise ValueError('Active voices disappeared')
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=409, detail=(
                    'Active voices require inspection; existing files were preserved.')) from error
            validate_book_json_bytes(voice_bytes, dict, 422, "Active voices")
            replacements[voice_name] = voice_bytes
        removals = [os.path.basename(path) for path in _get_saved_book_companions(dest)
                    if os.path.basename(path) not in replacements]
        source_path = active_state.get('input_file_path')
        saving_active_source = False
        if binding_raw is not None and isinstance(source_path, str):
            try:
                saving_active_source = os.path.samefile(source_path, dest)
                if saving_active_source:
                    # A case-insensitive filesystem may accept two spellings
                    # for one directory entry even when normcase is a no-op
                    # (as on macOS). Multiple hard links may be different entries:
                    # replacing one would leave the selected source unchanged.
                    if (os.path.islink(source_path) or os.path.islink(dest)
                            or os.stat(source_path).st_nlink != 1
                            or os.stat(dest).st_nlink != 1):
                        raise HTTPException(status_code=409, detail=(
                            'Saved source has an ambiguous path alias; check the current state before retrying.'))
            except FileNotFoundError as error:
                # A new saved name cannot yet be the selected existing file.
                if os.path.lexists(dest) or not os.path.isfile(source_path):
                    raise HTTPException(status_code=409, detail=(
                        'Could not verify the saved source identity; check the current state before retrying.')) from error
                saving_active_source = False
            except OSError as error:
                raise HTTPException(status_code=409, detail=(
                    'Could not verify the saved source identity; check the current state before retrying.')) from error
        if saving_active_source:
            # The selected source is the saved script itself. Update the active
            # binding and saved family in one recoverable transaction, otherwise
            # replacing the source leaves the active identity stale on next save.
            # The saved binding describes the original source, not the loaded
            # copy's self-reference. Advance it only from its verified old bytes.
            try:
                _, old_saved = capture_scope_file(SCRIPTS_DIR, os.path.basename(dest),
                                                   limit=MAX_SCRIPT_BYTES, include_bytes=True)
                _, old_saved_binding = capture_scope_file(
                    SCRIPTS_DIR, f'{safe_name}.selection_binding.json',
                    limit=MAX_BINDING_BYTES, include_bytes=True)
                if old_saved is None or old_saved_binding is None:
                    raise ValueError('Saved source or binding is missing')
                saved_binding = updated_saved_binding(old_saved_binding, old_saved, script_bytes)
            except (OSError, ValueError, TypeError, RecursionError) as error:
                raise HTTPException(status_code=409, detail=(
                    'Saved script identity requires inspection; existing files were preserved.')) from error
            updated = make_script_selection_binding(get_book_operation_token(DATA_DIR, state=active_state),
                hashlib.sha256(script_bytes).hexdigest(), script_bytes, source_path=source_path)
            updated = carry_scope_cut_evidence(binding_raw, updated)
            updated_raw = json.dumps(updated, sort_keys=True, separators=(',', ':')).encode()
            replacements[f'{safe_name}.selection_binding.json'] = saved_binding
            relative = lambda path: os.path.relpath(path, DATA_DIR).replace(os.sep, '/')
            root_replacements = {relative(os.path.join(SCRIPTS_DIR, name)): value
                                 for name, value in replacements.items()}
            root_replacements[BINDING_NAME] = updated_raw
            root_removals = [relative(os.path.join(SCRIPTS_DIR, name)) for name in removals]
            apply_book_state_locked(DATA_DIR, root_replacements, root_removals)
        else:
            apply_book_state_locked(SCRIPTS_DIR, replacements, removals)
    logger.info(f"Script saved as '{safe_name}'")
    return {"status": "saved", "name": safe_name}


@router.post("/api/scripts/save")
async def save_script(request: ScriptSaveRequest):
    """Save the current annotated_script.json (and voice_config.json) under a name."""
    with translate_voice_storage_errors(book=True):
        return await asyncio.to_thread(_save_script_sync, request)


class ScriptLoadRequest(BaseModel):
    name: str
    expected_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

def _refuse_inspection(detail):
    raise HTTPException(status_code=409, detail=detail)


@router.post("/api/scripts/load")
async def load_script(request: ScriptLoadRequest):
    'Load a saved script, replacing the current annotated_script.json and chunks.'
    with translate_voice_storage_errors(book=True):
        return await asyncio.to_thread(_load_script_sync, request)


def _load_script_sync(request: ScriptLoadRequest):
    """Load a saved script, replacing the current annotated_script.json and chunks."""
    safe_name = _require_saved_book_name(request.name)

    src = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")

    # The durable book transaction protects the entire switch, including old
    # exports and recovery sidecars, rather than publishing unrelated copies.
    # Task admission stays kernel-held (hold_task_mutex=False), but the GPU
    # mutex is taken only AFTER every book/journal wait: an edit holds the
    # book journal while waiting for that mutex, so holding it here first
    # deadlocks the load into a 409 and blocks the editor meanwhile. Release
    # kernel admission before waking local claimants waiting on the GPU mutex.
    with (contextlib.ExitStack() as task_mutex,
          ensure_book_switch_allowed(hold_task_mutex=False),
          ensure_book_state(DATA_DIR, timeout=0.25),
          ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR, timeout=0.25),
          file_lock(src, timeout=0.25), file_lock(SCRIPT_PATH, timeout=0.25),
          file_lock(VOICE_CONFIG_PATH, timeout=0.25), file_lock(CHUNKS_PATH, timeout=0.25),
          file_lock(os.path.join(DATA_DIR, BINDING_NAME), timeout=0.25)):
        task_mutex.enter_context(_gpu_lock)
        if not os.path.isfile(src):
            raise HTTPException(status_code=404, detail=f"Saved script '{request.name}' not found.")
        _require_saved_book_idle()
        busy = [k for k in ("audio", "script", "review", "persona", "nicknames",
                            "audacity_export", "m4b_export", "chapter_export")
                if is_task_running(k, process_state)]
        if busy:
            raise HTTPException(status_code=409,
                detail=f"Cannot load a script while these tasks are running: {', '.join(busy)}.")
        try:
            script_info, script_bytes = capture_scope_file(SCRIPTS_DIR, os.path.basename(src),
                                                          limit=MAX_SCRIPT_BYTES, include_bytes=True)
            if script_bytes is None:
                raise ValueError('Saved script disappeared')
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise HTTPException(status_code=409, detail=(
                'Saved script identity requires inspection; existing files were preserved.')) from error
        load_entries = validate_book_json_bytes(script_bytes, list, 400, "Saved script")
        script_sha256 = script_info.get('sha256') if script_info.get('exists') else None
        if script_sha256 is None:
            script_sha256 = hashlib.sha256(script_bytes).hexdigest()
        if request.expected_revision is not None:
            try:
                from collection_overview import compute_saved_book_revision
                current_revision = compute_saved_book_revision(
                    SCRIPTS_DIR, safe_name, script_bytes=script_bytes,
                    script_sha256=script_sha256, script_entries=load_entries)
            except (OSError, ValueError, TypeError, RecursionError) as error:
                raise HTTPException(status_code=409, detail=(
                    'Saved script identity requires inspection; existing files were preserved.')) from error
            if current_revision != request.expected_revision:
                raise HTTPException(status_code=409, detail=(
                    'The saved book changed after the collection overview was shown; show it again before loading.'))
        saved_binding_path = os.path.splitext(src)[0] + '.selection_binding.json'
        try:
            _, saved_binding_raw = capture_scope_file(SCRIPTS_DIR, os.path.basename(saved_binding_path),
                                                       limit=MAX_BINDING_BYTES, include_bytes=True)
            if saved_binding_raw is not None:
                saved_binding = parse_script_binding(saved_binding_raw)
                if not saved_binding_matches(saved_binding, script_sha256=script_sha256,
                                             entries=load_entries):
                    raise ValueError('Saved script differs from its binding')
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise HTTPException(status_code=409, detail='Saved script identity requires inspection; existing files were preserved.') from error
        try:
            capture_scope_file(DATA_DIR, BINDING_NAME, limit=MAX_BINDING_BYTES)
        except (OSError, ValueError):
            _refuse_inspection('Active script identity requires inspection; existing files were preserved.')
        try:
            get_publication_source_capture(src)
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=409, detail=f'Saved publication provenance requires review: {error}') from error
        from project_scope_exports import read_publication_journal, read_set_journal
        if (read_publication_journal(DATA_DIR) is not None
                or read_set_journal(DATA_DIR) is not None):
            raise_book_record_fault(get_waiting_export_fault(DATA_DIR))
        prior_state_valid = True
        try:
            state = read_book_state_bounded(DATA_DIR)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Loading a saved book can replace malformed active JSON. The
            # prior bytes still belong to the switch's rollback, but they
            # cannot establish an eligible export receipt.
            state = {}
            prior_state_valid = False
        except (OSError, ValueError):
            _refuse_inspection('Active book state requires inspection; existing files were preserved.')
        # The previous book's identity, read through the same snapshot the
        # translation preview uses for its book binding. Proposals are kept
        # only when the loaded book is that same book; a different book must
        # not inherit the previous book's reviewable proposals. An unreadable
        # active workspace is NOT a reason to refuse the load (the load path
        # was tolerant of it before this preview existed): an unknown previous
        # identity can never equal a saved book id, so its proposals are
        # treated as another book's and discarded below.
        try:
            previous_book_id = get_book_snapshot(
                DATA_DIR, allow_missing_script=True, include_voices=False,
                include_script=False)["book_id"]
        except (OSError, ValueError, TypeError, RecursionError):
            previous_book_id = None
        metadata, bracket_roles, model_system = _capture_saved_book_metadata(safe_name)
        if _get_saved_book_id is _DEFAULT_GET_SAVED_BOOK_ID:
            raw_book_id = metadata.get("book_id") if isinstance(metadata, dict) else None
            book_id = (secure_filename(raw_book_id) if isinstance(raw_book_id, str) else "") or safe_name
        else:
            book_id = _get_saved_book_id(safe_name)
        cue_bytes, rendition_bytes = _capture_sound_companions(SCRIPTS_DIR,
            os.path.basename(get_saved_sound_design_path(src)),
            os.path.basename(get_saved_sound_renditions_path(src)), book_id)
        # Refuse corrupt active metadata before replacing it, retaining recovery
        # files. Valid old-book metadata may be replaced by the selected snapshot.
        _capture_sound_companions(DATA_DIR, ACTIVE_CUES, ACTIVE_RENDITIONS, state.get('active_book_id'))
        prior_book_token = None
        prior_book_label = ''
        prior_retired_rows = []
        if prior_state_valid and (os.path.exists(CHUNKS_PATH)
                                  or os.path.exists(get_chunk_status_journal_path(CHUNKS_PATH))):
            try:
                from book_state_transaction import get_book_operation_identity
                from project import ProjectManager
                prior_book_token = get_book_operation_token(DATA_DIR, state=state)
                prior_book_label = get_book_operation_identity(DATA_DIR, state=state)[1] or ''
                prior_retired_rows = ProjectManager(
                    DATA_DIR, create_audio_dir=False)._get_saved_chunks_locked()
            except (FileNotFoundError, ValueError, RecursionError):
                prior_book_token = None
                prior_retired_rows = []
        state.update(active_book_id=book_id, input_file_path=src,
                     book_generation=uuid.uuid4().hex)
        receipts, _ledger_raw = read_publication_receipts(DATA_DIR, include_bytes=True)
        if _ledger_raw is not None:
            write_publication_ledger(DATA_DIR, _ledger_raw)
            compacted_receipts = get_compacted_publication_receipts(receipts,
                get_book_operation_token(DATA_DIR, state=state), None)
        state.pop('script_selection_pending', None)
        state.pop('script_binding_required', None)
        state.pop('_source_scope', None)
        state['_source_scope_exports'] = get_scope_export_inventory(DATA_DIR)
        # The book's date order (#1546) and bracket choice (#2808) travel with it.
        saved_order = metadata.get(DATE_ORDER_KEY) if isinstance(metadata, dict) else None
        if saved_order in DATE_ORDER_CHOICES:
            state[DATE_ORDER_KEY] = saved_order
        else:
            state.pop(DATE_ORDER_KEY, None)
        if bracket_roles:
            state[BRACKET_ROLES_KEY] = bracket_roles
        else:
            state.pop(BRACKET_ROLES_KEY, None)
        state.pop(MODEL_SYSTEM_KEY, None)
        if model_system:
            state[MODEL_SYSTEM_KEY] = True
        state[SCRIPT_BRACKET_CHOICE_KEY] = get_bracket_choice_fields(bracket_roles, model_system)
        if is_json_depth_exceeded(state):
            _refuse_inspection("Active book state requires inspection; existing files were preserved.")
        replacements = {os.path.relpath(SCRIPT_PATH, DATA_DIR): script_bytes,
                        "state.json": json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8")}
        if _ledger_raw is not None:
            replacements[PUBLICATIONS_FILE] = compacted_receipts
        if saved_binding_raw is not None:
            token = get_book_operation_token(DATA_DIR, state=state)
            binding = make_script_selection_binding(token, hashlib.sha256(script_bytes).hexdigest(),
                                                    script_bytes, source_path=src)
            binding = carry_scope_cut_evidence(saved_binding_raw, binding)
            replacements[BINDING_NAME] = json.dumps(binding, sort_keys=True, separators=(',', ':')).encode()
            state['script_binding_required'] = True
            replacements['state.json'] = json.dumps(state, ensure_ascii=False, indent=2).encode('utf-8')
        if cue_bytes is not None:
            replacements[ACTIVE_CUES] = cue_bytes
        if rendition_bytes is not None:
            replacements[ACTIVE_RENDITIONS] = rendition_bytes
        removals = [AUDIOBOOK_PATH, M4B_PATH, os.path.join(DATA_DIR, "audacity_export.zip"),
                    os.path.join(DATA_DIR, CHAPTER_EXPORT_DIR), CHUNKS_PATH,
                    get_chunk_status_journal_path(CHUNKS_PATH),
                    *get_generation_checkpoint_artifacts(_checkpoint_path(SCRIPT_PATH)),
                    *get_generation_checkpoint_artifacts(three_pass_checkpoint_path(SCRIPT_PATH)),
                    three_pass_manifest_path(SCRIPT_PATH),
                    *get_generation_checkpoint_artifacts(get_generation_checkpoint_path(SCRIPT_PATH)),
                    get_generation_quality_path(SCRIPT_PATH)]
        # Reloading the same book keeps its reviewable proposals (they stay
        # bound to that book_id and the stale check still applies). Proposals
        # from another book are discarded after the switch commits, by the
        # best-effort removal below: they are optional review artifacts and a
        # failed removal must never turn a committed book load into an error.
        discard_another_book_proposals = previous_book_id != book_id
        if saved_binding_raw is None:
            removals.append(os.path.join(DATA_DIR, BINDING_NAME))
        if cue_bytes is None:
            removals.append(os.path.join(DATA_DIR, ACTIVE_CUES))
        if rendition_bytes is None:
            removals.append(os.path.join(DATA_DIR, ACTIVE_RENDITIONS))
        companion = os.path.join(SCRIPTS_DIR, f"{safe_name}.voice_config.json")
        if os.path.lexists(companion):
            try:
                _, voice_bytes = capture_scope_file(SCRIPTS_DIR, os.path.basename(companion),
                                                     limit=MAX_SCRIPT_BYTES, include_bytes=True)
                if voice_bytes is None:
                    raise ValueError('Saved voices disappeared')
            except (OSError, ValueError) as error:
                raise HTTPException(status_code=409, detail=(
                    'Saved voices require inspection; existing files were preserved.')) from error
            validate_book_json_bytes(voice_bytes, dict, 400, "Saved voices")
            replacements[os.path.relpath(VOICE_CONFIG_PATH, DATA_DIR)] = voice_bytes
        else:
            removals.append(VOICE_CONFIG_PATH)
        if len(replacements['state.json']) > 4 * 1024**2:
            _refuse_inspection('Loaded book state exceeds the readable bound; existing files were preserved.')
        from audio_take_history import preserve_retired_takes
        with preserve_retired_takes(DATA_DIR, prior_retired_rows if prior_book_token else None, prior_book_token,
                                    book_label=prior_book_label, reason='book_load'):
            apply_book_state_locked(DATA_DIR, replacements,
                                    [os.path.relpath(path, DATA_DIR) for path in removals],
                                    restore_export_receipts=prior_state_valid and _ledger_raw is not None)
        if discard_another_book_proposals:
            _discard_another_book_proposals()
        # Identity seam for the loading tab (DS3074): derive the response
        # token from the committed B state WHILE STILL under this load's
        # book-state lease, using the exact state record just committed.
        # An unscoped current-state read after releasing ownership could
        # return another tab's newer book C for a load of B. Failure to
        # derive yields None, which the client treats as no authority:
        # its next unscoped read must not adopt any server book.
        try:
            book_identity_token = get_book_operation_token(DATA_DIR, state=state)
        except (OSError, ValueError):
            book_identity_token = None

    logger.info(f"Script '{request.name}' loaded")
    return {"status": "loaded", "name": request.name,
            "book_identity_token": book_identity_token}


class ScriptPreflightRequest(BaseModel):
    source_filename: str | None = None


def _capture_saved_script_bytes(filename: str, *, name: str | None = None) -> bytes:
    """Capture one confined saved script file without following links or blocking on FIFOs."""
    try:
        _, script_bytes = capture_scope_file(
            SCRIPTS_DIR, filename, limit=MAX_SCRIPT_BYTES, include_bytes=True,
        )
        if script_bytes is None:
            if name is not None:
                raise HTTPException(status_code=404, detail=f"Saved script '{name}' not found.")
            raise ValueError('Saved script disappeared')
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409,
                            detail='Saved script identity requires inspection.') from exc
    return script_bytes


def _validate_uploaded_source_name(source_filename: str) -> str:
    safe_source = _require_safe_filename(source_filename, "Invalid source filename.")
    if not safe_source.lower().endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="Source must be a TXT or Markdown file.")
    return safe_source


def _capture_uploaded_source(safe_source: str) -> tuple[bytes, str]:
    """Capture and strictly UTF-8 decode one confined uploaded TXT/MD source."""
    try:
        if not os.path.lexists(UPLOADS_DIR) and is_plain_path(UPLOADS_DIR):
            source_bytes = None
        else:
            _, source_bytes = capture_scope_file(
                UPLOADS_DIR, safe_source, limit=MAX_SCRIPT_BYTES, include_bytes=True,
            )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail='Source file identity requires inspection.') from exc
    if source_bytes is None:
        raise HTTPException(status_code=404, detail=f"Uploaded source '{safe_source}' not found.")
    try:
        source_text = source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="Source file is not valid UTF-8.") from exc
    return source_bytes, source_text


@router.post("/api/scripts/{name}/preflight")
async def preflight_saved_script(name: str, request: ScriptPreflightRequest):
    'Audit a saved script and optional uploaded source without changing either.'
    return await asyncio.to_thread(_preflight_saved_script_sync, name, request)


def _preflight_saved_script_sync(name: str, request: ScriptPreflightRequest):
    with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
        """Audit a saved script and optional uploaded source without changing either."""
        safe_name = _require_saved_book_name(name)
        script_bytes = _capture_saved_script_bytes(f"{safe_name}.json", name=name)
        try:
            entries = loads_bounded(script_bytes.decode("utf-8"), max_depth=SCRIPT_MAX_JSON_DEPTH)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(status_code=422, detail=f"Saved script '{name}' is not valid JSON.") from exc
        if not isinstance(entries, list):
            raise HTTPException(status_code=422, detail=f"Saved script '{name}' must contain a list of entries.")

        source_text = None
        if request.source_filename:
            safe_source = _validate_uploaded_source_name(request.source_filename)
            _, source_text = _capture_uploaded_source(safe_source)

        return audit_script(entries, source_text, is_generic_speaker)


class ScriptRepairRequest(BaseModel):
    source_filename: str
    expected_sha256: str | None = None


class SpeakerSelection(BaseModel):
    entry_number: int = Field(ge=1)
    expected_speaker: str
    new_speaker: str


class SpeakerRepairRequest(BaseModel):
    expected_sha256: str | None = None
    selections: list[SpeakerSelection] = Field(default_factory=list)


class FrontMatterSelection(BaseModel):
    entry_number: int = Field(ge=1, strict=True)
    expected_text: str


class DirectionSelection(BaseModel):
    entry_number: int = Field(ge=1, strict=True)
    expected_instruct: str
    new_instruct: str


class ContentRepairRequest(BaseModel):
    expected_sha256: str
    front_matter_removals: list[FrontMatterSelection] = Field(default_factory=list)
    direction_changes: list[DirectionSelection] = Field(default_factory=list)


def _raise_invalid_repair_script(exc=None):
    raise HTTPException(status_code=422, detail="Saved script must contain a JSON array.") from exc


def _call_repair_op(fn, *args):
    try:
        return fn(*args)
    except RecursionError as exc:
        _raise_invalid_repair_script(exc)


def get_repair_script_snapshot(path):
    """Parse and hash the same captured script bytes for preview and apply."""
    script_bytes = _capture_saved_script_bytes(os.path.basename(path))
    try:
        entries = loads_bounded(script_bytes.decode("utf-8"), max_depth=SCRIPT_MAX_JSON_DEPTH)
    except (ValueError, RecursionError) as exc:
        _raise_invalid_repair_script(exc)
    if not isinstance(entries, list):
        raise HTTPException(status_code=422, detail="Saved script must contain a JSON array.")
    return script_bytes, hashlib.sha256(script_bytes).hexdigest(), entries


def _load_repair_inputs(name, source_filename):
    safe_name = _require_saved_book_name(name)
    safe_source = _validate_uploaded_source_name(source_filename)
    script_path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
    if not os.path.lexists(script_path):
        raise HTTPException(status_code=404, detail=f"Saved script '{name}' not found.")
    script_bytes, _script_sha256, entries = get_repair_script_snapshot(script_path)
    source_bytes, source_text = _capture_uploaded_source(safe_source)
    if not isinstance(entries, list):
        raise HTTPException(status_code=422, detail="Saved script must contain a JSON array.")
    combined_sha256 = hashlib.sha256(
        hashlib.sha256(script_bytes).digest() + hashlib.sha256(source_bytes).digest()
    ).hexdigest()
    return script_path, combined_sha256, _call_repair_op(build_deterministic_repair, entries, source_text)


@router.post("/api/scripts/{name}/repair/deterministic/preview")
async def preview_deterministic_repair(name: str, request: ScriptRepairRequest):
    'Preview only source-proven Unicode and adjacent-duplicate repairs.'
    return await asyncio.to_thread(_preview_deterministic_repair_sync, name, request)


def _preview_deterministic_repair_sync(name: str, request: ScriptRepairRequest):
    with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
        """Preview only source-proven Unicode and adjacent-duplicate repairs."""
        _path, sha256, repair = _load_repair_inputs(name, request.source_filename)
        return {"sha256": sha256, "changes": repair["changes"], "unresolved": repair["unresolved"],
                "notes": repair.get("notes", []),
                "result_entry_count": len(repair["entries"])}


@router.post("/api/scripts/{name}/repair/deterministic/apply")
async def apply_deterministic_repair(name: str, request: ScriptRepairRequest):
    'Apply an unchanged preview, preserving the original in a timestamped backup.'
    return await asyncio.to_thread(_apply_deterministic_repair_sync, name, request)


def _apply_deterministic_repair_sync(name: str, request: ScriptRepairRequest):
    with _saved_mutation_admission():
        _require_saved_book_idle()
        """Apply an unchanged preview, preserving the original in a timestamped backup."""
        if not request.expected_sha256:
            raise HTTPException(status_code=400, detail="expected_sha256 from preview is required.")
        safe_name = _require_saved_book_name(name)
        script_path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
        try:
            with file_lock(script_path, timeout=0.25):
                path, sha256, repair = _load_repair_inputs(name, request.source_filename)
                if sha256 != request.expected_sha256:
                    raise HTTPException(status_code=409, detail="Script changed after preview; preview it again.")
                if repair["unresolved"]:
                    raise HTTPException(status_code=409, detail="Repair has unresolved findings and was not applied.")
                if not repair["changes"]:
                    return {"status": "unchanged", "sha256": sha256, "changes": [],
                            "notes": repair.get("notes", [])}
                backup = _publish_saved_repair(path, repair["entries"])
        except TimeoutError as exc:
            raise HTTPException(status_code=409, detail="Script is busy; retry the preview.") from exc
        return {"status": "repaired", "backup": os.path.basename(backup),
                "changes": repair["changes"], "result_entry_count": len(repair["entries"])}


@router.get("/api/scripts/{name}/repair/speakers/preview")
async def preview_speaker_repair(name: str):
    return await asyncio.to_thread(_preview_speaker_repair_sync, name)


def _preview_speaker_repair_sync(name: str):
    with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
        safe_name = _require_saved_book_name(name)
        path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
        if not os.path.lexists(path):
            raise HTTPException(status_code=404, detail=f"Saved script '{name}' not found.")
        _script_bytes, sha256, entries = get_repair_script_snapshot(path)
        return {"sha256": sha256, "candidates": build_speaker_review(entries)}


@router.post("/api/scripts/{name}/repair/speakers/apply")
async def apply_speaker_repair(name: str, request: SpeakerRepairRequest):
    return await asyncio.to_thread(_apply_speaker_repair_sync, name, request)


def _apply_speaker_repair_sync(name: str, request: SpeakerRepairRequest):
    with _saved_mutation_admission():
        _require_saved_book_idle()
        if not request.expected_sha256:
            raise HTTPException(status_code=400, detail="expected_sha256 from preview is required.")
        safe_name = _require_saved_book_name(name)
        path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
        with translate_voice_storage_errors(book=True):
            with file_lock(path, timeout=0.25), contextlib.ExitStack() as locks:
                for companion in _get_saved_book_companions(path):
                    locks.enter_context(file_lock(companion, timeout=0.25))
                if not os.path.lexists(path):
                    raise HTTPException(status_code=404, detail=f"Saved script '{name}' not found.")
                active_source = saved_script_is_active_source(DATA_DIR, path)
                if active_source:
                    raise HTTPException(status_code=409, detail=(
                        'This saved book is currently loaded; switch books before repairing it.'))
                script_bytes, sha256, entries = get_repair_script_snapshot(path)
                if sha256 != request.expected_sha256:
                    raise HTTPException(status_code=409, detail="Script changed after preview; preview it again.")
                try:
                    repair = _call_repair_op(
                        apply_speaker_selections, entries, [item.model_dump() for item in request.selections])
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                if not repair["changes"]:
                    return {"status": "unchanged", "changes": []}
                backup = get_timestamped_backup_path(path)
                voice_path = os.path.splitext(path)[0] + ".voice_config.json"
                voice_backup = (get_timestamped_backup_path(voice_path)
                                if os.path.lexists(voice_path) else None)
                for candidate in (backup, voice_backup):
                    if candidate and os.path.lexists(candidate):
                        raise HTTPException(status_code=409, detail="Repair backup already exists; retry the repair.")
                replacements = {
                    os.path.basename(path): json.dumps(repair["entries"], ensure_ascii=False, indent=2).encode("utf-8"),
                    os.path.basename(backup): script_bytes,
                }
                replacements.update(_get_normalization_meta_replacement(
                    path, replacements[os.path.basename(path)]))
                binding = _saved_repair_binding(path, script_bytes, replacements[os.path.basename(path)])
                if binding is not None:
                    replacements[os.path.basename(os.path.splitext(path)[0] + '.selection_binding.json')] = binding
                if voice_backup:
                    try:
                        _, voice_bytes = capture_scope_file(
                            SCRIPTS_DIR, os.path.basename(voice_path),
                            limit=MAX_SCRIPT_BYTES, include_bytes=True)
                        if voice_bytes is None:
                            raise ValueError('Saved voices disappeared')
                    except (OSError, ValueError) as error:
                        raise HTTPException(status_code=409,
                                            detail="Saved voices must be a regular file.") from error
                    replacements[os.path.basename(voice_backup)] = voice_bytes
                # Entry-level reassignment cannot prove a voice identity rename.
                # Preserve the exact assignments for recovery, then require a
                # fresh cast instead of carrying obsolete approvals forward.
                removals = [os.path.basename(companion) for companion in _get_saved_book_companions(path)
                            if companion not in (os.path.splitext(path)[0] + ".meta.json",
                                                 os.path.splitext(path)[0] + '.selection_binding.json',
                                                 get_publication_source_path(path),
                                                 get_saved_sound_design_path(path),
                                                 get_saved_sound_renditions_path(path))]
                apply_book_state_locked(SCRIPTS_DIR, replacements, removals)
        return {"status": "repaired", "backup": os.path.basename(backup),
                "changes": repair["changes"],
                "voice_config_invalidated": bool(voice_backup),
                "voice_config_backup": os.path.basename(voice_backup) if voice_backup else None,
                "active_voice_config_backup": None,
                "message": "Speaker assignments changed; assign and approve voices again before rendering."}


@router.get("/api/scripts/{name}/repair/content/preview")
async def preview_content_repair(name: str):
    return await asyncio.to_thread(_preview_content_repair_sync, name)


def _preview_content_repair_sync(name: str):
    with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
        safe_name = _require_saved_book_name(name)
        path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
        if not os.path.lexists(path):
            raise HTTPException(status_code=404, detail=f"Saved script '{name}' not found.")
        _script_bytes, sha256, entries = get_repair_script_snapshot(path)
        return {"sha256": sha256, **build_content_review(entries)}


@router.post("/api/scripts/{name}/repair/content/apply")
async def apply_content_repair(name: str, request: ContentRepairRequest):
    return await asyncio.to_thread(_apply_content_repair_sync, name, request)


def _apply_content_repair_sync(name: str, request: ContentRepairRequest):
    with _saved_mutation_admission(timeout=CONTENT_REPAIR_LOCK_TIMEOUT):
        _require_saved_book_idle()
        safe_name = _require_saved_book_name(name)
        path = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
        try:
            with file_lock(path, timeout=CONTENT_REPAIR_LOCK_TIMEOUT):
                if not os.path.lexists(path):
                    raise HTTPException(status_code=404, detail=f"Saved script '{name}' not found.")
                _script_bytes, sha256, entries = get_repair_script_snapshot(path)
                if sha256 != request.expected_sha256:
                    raise HTTPException(status_code=409, detail="Script changed after preview; preview it again.")
                try:
                    repair = _call_repair_op(
                        apply_content_selections,
                        entries, [item.model_dump() for item in request.front_matter_removals],
                        [item.model_dump() for item in request.direction_changes])
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                if not repair["changes"]:
                    return {"status": "unchanged", "changes": []}
                backup = _publish_saved_repair(path, repair["entries"])
        except TimeoutError as exc:
            raise HTTPException(status_code=409, detail="Script is busy; preview it again.") from exc
        return {"status": "repaired", "backup": os.path.basename(backup),
                "changes": repair["changes"], "result_entry_count": len(repair["entries"])}

def _delete_script_sync(name):
    safe_name = _require_saved_book_name(name)
    filepath = os.path.join(SCRIPTS_DIR, f"{safe_name}.json")
    artifacts = [filepath, *_get_saved_book_companions(filepath)]
    with _saved_mutation_admission(), contextlib.ExitStack() as locks:
        _require_saved_book_idle()
        for path in artifacts:
            locks.enter_context(file_lock(path, timeout=0.25))
        if not os.path.isfile(filepath):
            raise HTTPException(status_code=404, detail=f"Saved script '{name}' not found.")
        if saved_script_is_active_source(DATA_DIR, filepath):
            raise HTTPException(status_code=409,
                                detail='This saved book is currently loaded; switch books before deleting it.')
        try:
            apply_book_state_locked(SCRIPTS_DIR, {}, [os.path.basename(path) for path in artifacts])
        except (TimeoutError, OSError, ValueError) as error:
            _raise_publication_book_fault(error)
    logger.info(f"Script '{name}' deleted")
    return {"status": "deleted", "name": name}


@router.delete("/api/scripts/{name}")
async def delete_script(name: str):
    """Delete a saved script."""
    with translate_voice_storage_errors(book=True):
        return await asyncio.to_thread(_delete_script_sync, name)
