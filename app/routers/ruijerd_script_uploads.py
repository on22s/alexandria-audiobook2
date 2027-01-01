"""Script source upload and preview routes split from routers.script (#4261)."""

import asyncio
import contextlib
import hashlib
import os
import re
import stat
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
import ruijerd_upload_store
from json_depth import SCRIPT_MAX_JSON_DEPTH, loads_bounded
from book_state_transaction import ensure_book_state, get_book_operation_token
from pathlib import Path
from typing import Optional
from core import (
    ScriptJSONRoute,
    AppError,
    mark_expected_probe_response,
    DATA_DIR,
    UPLOADS_DIR,
    _require_safe_filename,
    _save_upload_limited,
    ensure_active_book_usable,
)
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel
from diagnostics import redact_text
from utils import file_lock, is_path_inside
from alexandria_alignment import EPUB_CORRUPT_ARCHIVE_ERRORS
from epub_publication import get_epub_publication_candidate, get_epub_publication_origin
from project_scope_files import capture_scope_file
from source_upload_publication import (
    create_source_upload_stage,
    publish_completed_upload,
    publish_retained_epub_upload,
    get_retained_epub_name,
)
from source_upload_stage import UploadPublicationHeldError, get_upload_stage_accounting
from docx_preview import extract_docx_preview, MAX_ARCHIVE as MAX_DOCX_ARCHIVE
from docx_publication import DocxStorageLimit, publish_docx_upload
from publication_source import (
    PublicationSourceLimit,
    get_upload_publication_update,
    apply_publication_source_update,
    restore_publication_source_update,
    get_new_upload_publication_bytes,
)
from upload_operation import await_upload_operation
from ruijerd_epub_text_import import MAX_SCRIPT_UPLOAD_BYTES, extract_epub_text, logger
from ruijerd_upload_store import (
    SELECTABLE_SOURCE_EXTENSIONS,
    _apply_upload_selection,
    _encode_epub_text,
    _get_reusable_uploads,
    _is_candidate_upload_hash_match,
    _reuse_duplicate_upload,
    _select_upload,
)
from ruijerd_batch_script_jobs import BATCH_SOURCE_EXTENSIONS, DigestCache, get_older_reading_verdict
from ruijerd_script_requests import (
    MAX_UPLOAD_STORAGE_BYTES,
    _HELD_UPLOAD_DETAIL,
    _read_annotated_script_comparison,
)

router = APIRouter(route_class=ScriptJSONRoute)


@router.get("/api/uploads")
async def list_reusable_uploads():
    return await asyncio.to_thread(_get_reusable_uploads)


class ExistingUploadRequest(BaseModel):
    filename: str


@router.post("/api/uploads/select")
async def select_existing_upload(request: ExistingUploadRequest):
    path, token = await asyncio.to_thread(_select_upload, request.filename, include_identity=True)
    return {"status": "selected", "stored_filename": os.path.basename(path), "path": path,
            "book_identity_token": token}


SINGLE_NARRATOR_PREVIEW_CHARS = 4000


def _capture_active_source(*, probe=False, expected_book_token=None):
    """-> (identity, raw bytes, selection_pending) of the active book, captured together under the book lock.

    Read-only: takes no path input, reads only the active book's recorded
    source (state.json input_file_path), applies the existing ownership/size
    controls, and never writes. Decoding takes seconds for a long book, and
    a character approval doesn't wait for this lock, so the caller decodes
    the returned bytes after the lock is free (#4783).

    The read is descriptor-confined via project_scope_files.capture_scope_file
    (both for DOCX groups and for plain TXT/MD sources): a realpath/lstat
    check followed by open() is not sufficient here because a swapped source
    parent (e.g. a junction substituted after the check) would otherwise
    feed outside bytes under the trusted pathname. capture_scope_file opens
    via os.open and freezes the file version before/after the read, so any
    swap mid-read fails instead of returning outside bytes.
    """
    from docx_publication import capture_docx_group
    from project_scope_files import capture_scope_file
    from script_selection_binding import is_script_selection_pending

    def load_book_state():
        # Bounded strict selection-state reader shared with script
        # generation (duplicate keys, nonfinite numbers, size and
        # descriptor confinement). Missing is distinct from corrupt or
        # unreadable: safe_load_json would fold both into {} and
        # misreport a corrupt book as "No input file selected".
        from script_selection_binding import _read_selection_state
        try:
            return _read_selection_state(DATA_DIR, required=False)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=(
                "Active book state is corrupt; restore it before previewing the source.")) from error
        except OSError as error:
            raise HTTPException(status_code=409, detail=(
                "Active book state is unreadable; restore it before previewing the source.")) from error

    with ensure_book_state(DATA_DIR):
        state = load_book_state()
        source_path = state.get("input_file_path")
        if not isinstance(source_path, str) or not source_path:
            with mark_expected_probe_response(expected=probe and (source_path is None or source_path == '')):
                raise AppError(400, 'No input file selected for the active book.', key='error.upload.no_input_active')
        # Resolve exactly like the shared generation/source capture
        # resolver (_capture_raw_source): relative spellings resolve
        # against the process CWD, never silently against DATA_DIR, so
        # preview shows the exact source generation reads. Confine to
        # DATA_DIR by spelling (no trust yet); the descriptor capture
        # below re-checks containment and freezes file identity.
        root_abs = Path(os.path.abspath(DATA_DIR))
        source_abs = Path(os.path.abspath(source_path))
        try:
            relative = source_abs.relative_to(root_abs)
        except ValueError as error:
            raise HTTPException(status_code=403, detail="Active source is outside the book data directory.") from error
        if not relative.parts:
            raise HTTPException(status_code=403, detail="Active source is outside the book data directory.")
        # No dot-part check: both operands are abspath-normalized, so a
        # successful relative_to() can never yield '.'/'..'/'' parts (#1724 C082).
        resolved = os.path.realpath(source_abs)
        if not is_path_inside(resolved, os.path.realpath(DATA_DIR)):
            raise HTTPException(status_code=403, detail="Active source is outside the book data directory.")
        try:
            group = capture_docx_group(source_abs, owning_root=DATA_DIR)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=(
                "Active source could not be verified; inspect it in Script instead.")) from error
        except OSError as error:
            # A member deleted/made unreadable mid-capture is a clear refusal,
            # never an unhandled 500 (#1724 C028).
            raise HTTPException(status_code=409, detail=(
                "Active source could not be verified; inspect it in Script instead.")) from error
        imported_source_name = None
        if group is not None:
            raw = group["text_bytes"]
            if not isinstance(raw, bytes):
                raise HTTPException(status_code=409, detail=(
                    "Active source could not be verified; inspect it in Script instead."))
            # Reuse the capture proof digest instead of re-hashing (#1724 C065).
            source_sha256 = group["proofs"]["text"]["sha256"]
            # Verified imported identity from the DOCX receipt (DS3007):
            # the selected/imported document is distinct from the
            # retained extracted-text file the excerpt actually shows.
            imported_source_name = group.get("uploaded_filename")
        else:
            extension = os.path.splitext(str(source_abs))[1].lower()
            if extension in (".docx", ".epub"):
                # Raw zip bytes are never source text: only the retained
                # DOCX group's text or an EPUB-derived extracted file previews.
                raise HTTPException(status_code=409, detail=(
                    "Source preview is unavailable for this file format; inspect the "
                    "extracted text in Script instead."))
            # JSON is a retained annotated script, not original source
            # prose: refuse honestly with saved-script guidance instead of
            # relabelling JSON as the extracted source.
            if extension == ".json":
                # Saved-library books stay honestly unavailable: no
                # verified prose link survives as readable original text,
                # and the annotated JSON is not original prose. No
                # provenance read is attempted here (DS3077).
                if (expected_book_token is not None
                        and get_book_operation_token(DATA_DIR, state=state) != expected_book_token):
                    raise HTTPException(409, 'Selected book changed; refresh ingest status.')
                with mark_expected_probe_response(expected=probe):
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "Source preview is unavailable for this saved book: no retained "
                            "original prose is linked to its saved script, and the annotated "
                            "JSON is not original prose. Inspect the saved script in Script "
                            "instead."
                        ),
                        headers={"X-Alexandria-Ingest-State": "saved"} if probe else None,
                    )
            if extension not in SELECTABLE_SOURCE_EXTENSIONS:
                raise HTTPException(status_code=409, detail=(
                    "Source preview is unavailable for this file format; inspect the "
                    "extracted text in Script instead."))
            try:
                proof, raw = capture_scope_file(DATA_DIR, relative.as_posix(),
                    limit=MAX_SCRIPT_UPLOAD_BYTES + 1, include_bytes=True)
            except ValueError as error:
                # The shared capture helper conflates size/hardlink/type in
                # untyped messages: use a conservative integrity refusal
                # instead of fragile English-substring classification.
                raise HTTPException(status_code=409, detail=(
                    "Active source could not be verified; inspect it in Script instead.")) from error
            except FileNotFoundError as error:
                raise HTTPException(status_code=404, detail="Active source file not found.") from error
            except OSError as error:
                raise HTTPException(status_code=409, detail=(
                    "Active source could not be verified; inspect it in Script instead.")) from error
            if not proof.get('exists'):
                raise HTTPException(status_code=404, detail="Active source file not found.")
            if not isinstance(raw, bytes):
                raise HTTPException(status_code=404, detail="Active source file not found.")
            source_sha256 = proof["sha256"]
        # One size/empty/source_name policy for both branches (#1724 C062).
        if len(raw) > MAX_SCRIPT_UPLOAD_BYTES:
            raise AppError(400, 'Source exceeds the upload storage limit.', key='error.upload.source_too_large')
        if not raw:
            raise AppError(400, 'Active source is empty; import a non-empty book first.', key='error.upload.source_empty')
        source_name = Path(source_abs).name
        # Derive the operation token from the already-loaded state instead
        # of re-reading state.json for every token use. Token derivation
        # can raise ValueError (filesystem admission/alias race): map it
        # to an honest 409, never an unhandled 500. Narrow try only.
        try:
            book_token = get_book_operation_token(DATA_DIR, state=state)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading the preview.")) from exc
        # Re-read state identity after the read so a concurrent selection cannot
        # bind this excerpt to a different book than the one returned.
        state_after = load_book_state()
        if state_after.get("input_file_path") != source_path:
            raise AppError(409, 'Active book changed while reading the preview.', key='safety.book.changed_while_preview')
        try:
            token_after = get_book_operation_token(DATA_DIR, state=state_after)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=(
                "Active book could not be verified while reading the preview.")) from exc
        if token_after != book_token:
            raise AppError(409, 'Active book changed while reading the preview.', key='safety.book.changed_while_preview')
        identity = {"book_token": book_token, "source_name": source_name,
                    "imported_source_name": imported_source_name, "source_sha256": source_sha256}
        return identity, raw, is_script_selection_pending(state)


def _get_source_facts(raw, *, include_metrics=False):
    """Decode a captured source and describe its text, or refuse a text that nobody can read. Needs no lock."""
    from source_encoding import get_decoded_source_text, is_lossy_source_encoding
    # Check the decoded document. Valid UTF-16 and UTF-32 contain zero
    # bytes even when the text contains no NUL character.
    text, encoding = get_decoded_source_text(raw)
    if is_lossy_source_encoding(encoding):
        # The decoder's last-resort replacement would show garbled text as
        # a confirmable excerpt; fail loud instead (#1724 C034).
        raise HTTPException(status_code=409, detail=(
            "Active source text could not be decoded; inspect it in Script instead."))
    if '\x00' in text:
        raise HTTPException(status_code=409, detail=(
            "Active source text could not be decoded; inspect it in Script instead."))
    # Zero-length check only (CR2068): do not strip-scan the whole
    # book. The bounded excerpt check below refuses empty, whitespace-
    # leading and whitespace-only previews honestly without certifying
    # whole-book emptiness; decoder/BOM/NUL/counts above are unchanged.
    if not text:
        raise AppError(400, 'Active source is empty; import a non-empty book first.', key='error.upload.source_empty')
    _excerpt = text[:SINGLE_NARRATOR_PREVIEW_CHARS]
    if not _excerpt.strip():
        raise HTTPException(status_code=400, detail=(
            "Source excerpt is empty or blank in the displayed excerpt; import a book whose beginning is readable before confirming."))
    # Zero-width/format-only excerpts (U+200B/U+2060/BOM-only) render
    # as nothing: refuse when the bounded excerpt has no readable,
    # non-format content. BOM followed by text stays valid; this
    # scans only the bounded excerpt, never the whole source.
    if not ''.join(char for char in _excerpt
                   if not char.isspace()
                   and unicodedata.category(char) not in ('Cf', 'Cc')):
        raise HTTPException(status_code=400, detail=(
            "Source excerpt is empty or blank in the displayed excerpt; import a book whose beginning is readable before confirming."))
    facts = {"encoding": encoding, "total_chars": len(text),
             "truncated": len(text) > SINGLE_NARRATOR_PREVIEW_CHARS, "text_start": _excerpt}
    if include_metrics:
        from project import get_chapter_heading_offsets
        words = sum(1 for _ in re.finditer(r'\S+', text))
        facts.update(word_count=words, chapter_count=len(get_chapter_heading_offsets(text)),
                     estimated_minutes=round(words / 150, 1))
    return facts


# The facts of a text depend on its bytes alone, and the Script tab asks at each visit (#4783).
_SOURCE_FACTS = DigestCache(16)


def _get_single_narrator_source_preview(*, include_metrics=False, probe=False, expected_book_token=None,
                                        identity_only=False):
    """Bounded, book-bound source preview for the single-narrator guide (#1724).

    Returns a truncated excerpt plus the source digest and book token so the
    client can bind inspection to this source. ``identity_only`` returns the
    digest, token and names without decoding, to check an earlier preview.
    """
    identity, raw, selection_pending = _capture_active_source(probe=probe, expected_book_token=expected_book_token)
    if identity_only:
        return identity
    if not include_metrics:
        return {**identity, **_get_source_facts(raw)}
    facts = _SOURCE_FACTS.get(identity['source_sha256'], lambda: _get_source_facts(raw, include_metrics=True))
    return {**identity, **facts, 'selection_pending': selection_pending, 'raw': raw}


def _get_script_ingest_status(expected_book_token=None):
    """Saved facts only, bounded by the existing descriptor-confined source read.

    No completed stage is inferred from a filename. A matching script is a
    source comparison, not proof that any particular model task ran.
    """
    from three_pass_generate import get_cast_from_data
    source = _get_single_narrator_source_preview(
        include_metrics=True, probe=True, expected_book_token=expected_book_token)
    if expected_book_token is not None and source['book_token'] != expected_book_token:
        raise HTTPException(409, 'Selected book changed; refresh ingest status.')
    cast = {'status': 'not_built', 'count': 0}
    relative = f'cast_lists/{source["source_sha256"]}.json'
    try:
        proof, raw = capture_scope_file(DATA_DIR, relative, limit=4 * 1024 * 1024, include_bytes=True)
        if proof.get('exists'):
            document = loads_bounded(raw, max_depth=SCRIPT_MAX_JSON_DEPTH)
            get_cast_from_data(document['cast'])
            cast = {'status': 'available', 'count': len(document['cast'])}
            if get_older_reading_verdict(document, source['raw'], source['source_sha256']):
                cast['from_older_reading'] = True
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError):
        cast = {'status': 'unavailable', 'count': 0}
    # Accepted source is usable for discovery before script publication. Never
    # inspect the previous book's saved script while this selection is pending.
    diff = {'status': 'not_built'} if source['selection_pending'] else _read_annotated_script_comparison(
        expected_source_sha256=source['source_sha256'])
    script = {'status': diff['status']}
    if diff.get('reason'):
        script['reason'] = diff['reason']
    # Include the source hash as well as selection identity: editing bytes
    # in place need not change the book operation token.
    after = _get_single_narrator_source_preview(identity_only=True)
    if any(source[key] != after[key] for key in ('book_token', 'source_sha256')):
        raise HTTPException(409, 'Source changed while reading ingest facts; refresh.')
    return {'book_token': source['book_token'],
            'source': {key: value for key, value in source.items() if key not in {'text_start', 'selection_pending', 'raw'}},
            'cast': cast, 'script': script}


@router.get('/api/script/ingest-status')
async def get_script_ingest_status(expected_book_token: Optional[str] = None):
    try:
        return await asyncio.to_thread(_get_script_ingest_status, expected_book_token)
    except TimeoutError:
        raise HTTPException(503, 'Book state is busy; retry ingest status.') from None
    except (ValueError, OSError) as error:
        raise HTTPException(409, 'Saved ingest facts could not be verified; refresh.') from error


@router.get("/api/single-narrator/source-preview")
async def get_single_narrator_source_preview():
    try:
        return await asyncio.to_thread(_get_single_narrator_source_preview)
    except TimeoutError:
        raise AppError(503, 'Book state is busy; retry the preview shortly.', key='error.book.busy_preview') from None
    except (ValueError, OSError) as exc:
        # Admission/recovery failures (root swap, invalid/legacy journal,
        # lock-file OSError) from ensure_book_state and token derivation
        # are honest 409 refusals, never unhandled 500. HTTPException is
        # not a ValueError/OSError, so inner 400/403/404 refusals pass through.
        raise HTTPException(status_code=409, detail=(
            "Active book could not be verified while reading the preview.")) from exc


def get_upload_storage_bytes():
    """Count named files and request-owned anonymous extents under the lease."""
    active_names, active_bytes = get_upload_stage_accounting(UPLOADS_DIR)
    named = 0
    with os.scandir(UPLOADS_DIR) as entries:
        for entry in entries:
            if entry.name in active_names:
                continue
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                named += entry.stat(follow_symlinks=False).st_size
            except FileNotFoundError:
                # Skip only a single vanished entry.  A missing,
                # inaccessible, or non-directory root after a successful
                # scandir open is a root failure, not free capacity:
                # re-open the root (O(1), failure-only) and let any
                # error propagate; success proves the root is present.
                with os.scandir(UPLOADS_DIR):
                    pass
                continue
    return named + active_bytes


@router.get("/api/uploads/docx-retained")
def get_docx_retained_uploads():
    from docx_retention import get_retained_docx_inventory
    return get_retained_docx_inventory(UPLOADS_DIR, MAX_UPLOAD_STORAGE_BYTES)


@router.get("/api/uploads/epub-retained")
def get_epub_retained_uploads():
    from source_upload_publication import get_retained_epub_inventory
    return get_retained_epub_inventory(UPLOADS_DIR, MAX_UPLOAD_STORAGE_BYTES)


@router.post("/api/upload")
async def upload_file(file: UploadFile = File(...), select_active: bool = True, include_extraction_report: bool = False,
                      docx_preview: bool = False, docx_confirmed: bool = False,
                      docx_preview_digest: Optional[str] = None):
    safe_name = _require_safe_filename(file.filename or "", "Invalid or empty filename")
    is_docx = safe_name.lower().endswith('.docx')
    if os.path.splitext(safe_name)[1].lower() not in BATCH_SOURCE_EXTENSIONS | {'.docx'}:
        raise AppError(400, 'Supported source formats are TXT, Markdown, EPUB and confirmed single-book DOCX.', key='error.upload.unsupported_format')
    if is_docx:
        if select_active or (not docx_preview and (not docx_confirmed
                or not re.fullmatch('[0-9a-f]{64}', docx_preview_digest or ''))):
            raise HTTPException(status_code=400, detail='DOCX requires preview, explicit confirmation and select_active=false before separate selection.')
        if docx_preview and (docx_confirmed or docx_preview_digest is not None):
            raise HTTPException(status_code=400, detail='DOCX preview cannot also confirm an upload.')
    elif docx_preview or docx_confirmed or docx_preview_digest is not None:
        raise HTTPException(status_code=400, detail='DOCX confirmation options require a DOCX file.')
    if select_active:
        await asyncio.to_thread(ensure_active_book_usable)  # Before the file is stored, not after.
    await asyncio.to_thread(os.makedirs, UPLOADS_DIR, exist_ok=True)
    # The lease is outside uploads so it is neither listed nor quota-counted.
    # Acquire in a worker; waiting for another upload must not block the loop.
    storage_lock = file_lock(UPLOADS_DIR + ".quota")
    try:
        _, cancelled = await await_upload_operation(asyncio.to_thread(storage_lock.__enter__))
    except TimeoutError as error:
        raise AppError(503, 'Upload storage is busy; retry shortly.', key='error.upload.storage_busy') from error
    if cancelled is not None:
        storage_lock.__exit__(None, None, None)
        raise cancelled
    owned_stages = []
    stage_cleanup = contextlib.ExitStack()
    selection = {'publication_started': False}
    def retain_selected_source(path=None):
        # Worker handoff: after publication starts its outcome may be unknown.
        # Preserve valid uploaded files/provenance even if cancellation or an I/O
        # error arrives after a book-state rename. They remain quota-accounted.
        selection['publication_started'] = True
    publication = publication_update = publication_bytes = None
    extraction_report = None
    upload_warnings = None
    epub_retained_bytes = None
    retained_stage = None
    retained_epub_path = None
    retained_unknown_error = None
    pending_retained_attach = False
    request_error = None
    try:
        available = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
        if available <= 0:
            raise AppError(413, 'Source upload storage limit reached.', key='error.upload.storage_limit')
        capture_limit = min(MAX_SCRIPT_UPLOAD_BYTES, available, MAX_DOCX_ARCHIVE if is_docx else MAX_SCRIPT_UPLOAD_BYTES)
        file_path, cancelled = await await_upload_operation(
            asyncio.to_thread(create_source_upload_stage, UPLOADS_DIR,
                              limit=capture_limit))
        owned_stages.append(file_path)
        stage_cleanup.callback(file_path.close)
        if cancelled is not None:
            raise cancelled
        _, cancelled = await await_upload_operation(
            _save_upload_limited(file, file_path, capture_limit))
        if cancelled is not None:
            raise cancelled
        if is_docx:
            try:
                raw, cancelled = await await_upload_operation(asyncio.to_thread(file_path.read_bytes))
                if cancelled is not None:
                    raise cancelled
                preview, cancelled = await await_upload_operation(asyncio.to_thread(extract_docx_preview, raw))
                if cancelled is not None:
                    raise cancelled
            except ValueError as error:
                raise HTTPException(status_code=400, detail=redact_text(str(error))) from error
            except (OSError, MemoryError) as error:
                raise HTTPException(status_code=503, detail='DOCX processing is temporarily unavailable.') from error
            if len(preview['text'].encode('utf-8')) > MAX_SCRIPT_UPLOAD_BYTES:
                raise AppError(413, 'Extracted DOCX text exceeds source upload limits.', key='error.upload.docx_text_too_large')
            if docx_preview:
                return {'status': 'preview', **preview}
            if preview['preview_digest'] != docx_preview_digest:
                raise AppError(409, 'DOCX preview changed; preview and accept this exact file again.', key='safety.upload.docx_preview_changed')
            remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
            try:
                result, cancelled = await await_upload_operation(asyncio.to_thread(
                    publish_docx_upload, file_path, preview, safe_name, remaining=remaining))
            except DocxStorageLimit as error:
                raise HTTPException(status_code=413, detail=str(error)) from error
            except UploadPublicationHeldError as error:
                raise HTTPException(status_code=503, detail=(
                    'DOCX upload could not be completed because the file appears '
                    'to be held by another program; the file may be held by '
                    'antivirus scanning or a sync tool. Try again shortly; any '
                    'already published recovery material remains retained. Check '
                    'existing uploads before retrying.')) from error
            except ValueError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
            except (OSError, MemoryError) as error:
                raise HTTPException(status_code=503, detail='DOCX publication was not confirmed; any already published recovery material remains retained. Check existing uploads before retrying.') from error
            if cancelled is not None:
                raise cancelled
            path, names = result
            return {'filename': file.filename, 'stored_filename': os.path.basename(path),
                    'path': path, 'reused': False, 'book_identity_token': None,
                    'docx_source': names, 'preview_digest': preview['preview_digest']}
        if safe_name.lower().endswith('.epub'):
            try:
                archive_bytes, cancelled = await await_upload_operation(
                    asyncio.to_thread(file_path.read_bytes))
                if cancelled is not None:
                    raise cancelled
                extracted, cancelled = await await_upload_operation(asyncio.to_thread(
                    extract_epub_text, safe_name, archive_bytes=archive_bytes,
                    include_navigation_only=True, include_report=include_extraction_report))
                if cancelled is not None:
                    raise cancelled
                # The extractor's own spine classification: no second pass over
                # the same bytes on the refusal path.
                text, extraction_report, navigation_only = extracted
                if extraction_report and extraction_report.get('navigation_labels_only'):
                    text = ''  # Pictures and contents labels are not story text.
            except (*EPUB_CORRUPT_ARCHIVE_ERRORS, ET.ParseError) as error:
                raise AppError(400, 'Failed to process EPUB: the archive is corrupt.',
                               key='error.upload.epub_corrupt') from error
            except FileNotFoundError as error:
                # Captured archive bytes are the parser's only input. A
                # missing-path error here describes a malformed internal EPUB
                # reference, not unavailable server storage.
                raise HTTPException(status_code=400, detail=(
                    'Failed to process EPUB: ' + redact_text(str(error)))) from error
            except (MemoryError, OSError) as error:
                raise HTTPException(status_code=503, detail=(
                    'EPUB processing is temporarily unavailable: ' +
                    redact_text(str(error)))) from error
            except Exception as error:
                raise HTTPException(status_code=400, detail=f"Failed to process EPUB: {redact_text(str(error))}") from error
            try:
                text_bytes, cancelled = await await_upload_operation(
                    asyncio.to_thread(_encode_epub_text, text))
            except (MemoryError, OSError) as error:
                raise HTTPException(status_code=503, detail=(
                    'EPUB processing is temporarily unavailable: ' +
                    redact_text(str(error)))) from error
            if cancelled is not None:
                raise cancelled
            if text_bytes is None:
                if navigation_only:
                    raise AppError(400, 'The only text document in this EPUB is the navigation document (contents page), which was skipped because a table of contents is not story text.', key='error.upload.epub_navigation_only')
                raise AppError(400, 'No readable text content found in EPUB.', key='error.upload.epub_empty')
            # Archive bytes are retained for read-aloud (#1779). Windows admits
            # one rename guard per directory, so the capture stage is closed
            # here and a fresh retained stage is published later from memory
            # (already bounded by the capture limit) once the TXT is new.
            epub_retained_bytes = archive_bytes
            _, cancelled = await await_upload_operation(asyncio.to_thread(file_path.close))
            if cancelled is not None:
                raise cancelled
            file_path = None
            available = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
            if len(text_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, available):
                raise AppError(413, 'Extracted EPUB text exceeds source upload storage limits.', key='error.upload.epub_text_too_large')
            def capture_publication():
                options = dict(filename=file.filename or safe_name,
                               text_sha256=hashlib.sha256(text_bytes).hexdigest())
                try:
                    return get_epub_publication_candidate(archive_bytes, **options)
                except (ValueError, KeyError, ET.ParseError, zipfile.BadZipFile, RuntimeError, ImportError) as error:
                    result = get_epub_publication_origin(archive_bytes, **options)
                    result['warnings'] = [
                        'Publication suggestions unavailable: ' + redact_text(str(error))[:2000]]
                    return result
            try:
                publication, cancelled = await await_upload_operation(
                    asyncio.to_thread(capture_publication))
            except ValueError as error:
                raise HTTPException(status_code=400, detail=(
                    'Invalid EPUB publication metadata: ' + redact_text(str(error)))) from error
            if cancelled is not None:
                raise cancelled
            safe_name = os.path.splitext(safe_name)[0] + '.txt'
            text_sha256 = hashlib.sha256(text_bytes).hexdigest()
            def find_duplicate_text():
                with ruijerd_upload_store._upload_dedupe_lock:
                    for entry in sorted(os.scandir(UPLOADS_DIR), key=lambda item: item.name):
                        try:
                            facts = os.lstat(entry.path)
                            if (not entry.is_file(follow_symlinks=False)
                                    or facts.st_nlink != 1
                                    or os.path.splitext(entry.name)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS
                                    or facts.st_size != len(text_bytes)):
                                continue
                            # Advisory cache pre-filter only: the retained
                            # EPUB fence checks original bytes, not this
                            # canonical TXT, so confirm its current bytes
                            # before selecting it.
                            if _is_candidate_upload_hash_match(entry.path, text_sha256):
                                return entry.path
                        except FileNotFoundError:
                            continue
                    return None
            canonical, cancelled = await await_upload_operation(asyncio.to_thread(find_duplicate_text))
            if cancelled is not None:
                raise cancelled
            if canonical is not None:
                file_path = canonical
                # Original-bytes authority (R5): a canonical TXT may only be
                # reused when an existing retained EPUB holds the identical
                # original bytes. A present retained file that differs
                # (different edition or tampered bytes) refuses before any
                # companion update; an untrusted/symlink/hardlink collision
                # also refuses without overwriting. A genuinely missing
                # retained file is attached below after quota reservation.
                from source_upload_publication import get_retained_epub_path
                canonical_retained = get_retained_epub_path(canonical)
                try:
                    retained_facts = os.lstat(canonical_retained)
                except FileNotFoundError:
                    pending_retained_attach = True
                except OSError as error:
                    raise HTTPException(status_code=409, detail=(
                        'Retained EPUB is unavailable; refusing to reuse the '
                        'canonical source. Inspect uploads via '
                        'GET /api/uploads/epub-retained before retrying.')) from error
                else:
                    if not stat.S_ISREG(retained_facts.st_mode) or retained_facts.st_nlink != 1:
                        raise HTTPException(status_code=409, detail=(
                            f"Retained EPUB '{os.path.basename(canonical_retained)}' "
                            'is not a regular single-link file; refusing to reuse foreign '
                            'or linked bytes. Remove the conflicting file manually via '
                            'GET /api/uploads/epub-retained before re-uploading.'))
                    if retained_facts.st_size > MAX_SCRIPT_UPLOAD_BYTES:
                        raise HTTPException(status_code=409, detail=(
                            f"Retained EPUB '{os.path.basename(canonical_retained)}' "
                            'exceeds the retained EPUB limit; refusing to reuse it. '
                            'Inspect uploads via GET /api/uploads/epub-retained.'))
                    try:
                        # Original-byte authority requires a fresh descriptor
                        # read with before/after identity checks. The dedupe
                        # cache's size/mtime key cannot prove retained bytes
                        # after a timestamp-preserving restore.
                        captured_retained, hash_cancelled = await await_upload_operation(
                            asyncio.to_thread(capture_scope_file, UPLOADS_DIR,
                                              os.path.basename(canonical_retained),
                                              limit=MAX_SCRIPT_UPLOAD_BYTES))
                        retained_identity, _raw = captured_retained
                        if not retained_identity['exists']:
                            raise ValueError('Retained EPUB disappeared during verification')
                        retained_sha = retained_identity['sha256']
                    except OSError as error:
                        raise HTTPException(status_code=409, detail=(
                            'Retained EPUB could not be verified; refusing to reuse '
                            'the canonical source.')) from error
                    except ValueError as error:
                        raise HTTPException(status_code=409, detail=(
                            'Retained EPUB identity changed during verification; '
                            'refusing to reuse the canonical source.')) from error
                    if hash_cancelled is not None:
                        raise hash_cancelled
                    new_sha = hashlib.sha256(epub_retained_bytes).hexdigest()
                    if retained_sha != new_sha:
                        raise HTTPException(status_code=409, detail=(
                            'Uploaded EPUB original differs from the retained EPUB '
                            'for this text; refusing to reuse the canonical source '
                            'or overwrite its provenance. Re-upload the exact '
                            'retained bytes, or remove the existing TXT / retained / '
                            'companion group via GET /api/uploads/epub-retained and '
                            'import this edition as a new book.'))
                    retained_epub_path = canonical_retained
            else:
                # One Windows guard at a time: publish retention first, then TXT.
                # Jointly select one stem for TXT + companion + retained so
                # collision numbering can never split the group (for example
                # retained book_2.source.epub alongside TXT book.txt).
                base, ext = os.path.splitext(safe_name)
                chosen_txt = chosen_retained = None
                for number in range(1, 1002):
                    candidate_txt = safe_name if number == 1 else f"{base}_{number}{ext}"
                    candidate_retained = get_retained_epub_name(candidate_txt)
                    if (os.path.lexists(os.path.join(UPLOADS_DIR, candidate_txt))
                            or os.path.lexists(os.path.join(UPLOADS_DIR, candidate_txt + '.publication.json'))
                            or os.path.lexists(os.path.join(UPLOADS_DIR, candidate_retained))):
                        continue
                    chosen_txt, chosen_retained = candidate_txt, candidate_retained
                    break
                if chosen_txt is None:
                    raise HTTPException(status_code=409, detail="Too many source upload filename collisions")
                safe_name, retained_name = chosen_txt, chosen_retained
                remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
                if len(epub_retained_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, remaining):
                    raise HTTPException(status_code=413, detail="Retained EPUB exceeds source upload storage limits.")
                # Reserve retained + TXT + companion together before any
                # publish so a companion-quota 413 leaves no orphan retained.
                companion_room = remaining - len(epub_retained_bytes) - len(text_bytes)
                if companion_room < 0:
                    raise HTTPException(status_code=413, detail="Retained EPUB and extracted text exceed source upload storage limits.")
                try:
                    _early_companion, early_cancelled = await await_upload_operation(asyncio.to_thread(
                        get_new_upload_publication_bytes, text_sha256, publication, companion_room))
                except PublicationSourceLimit as error:
                    raise HTTPException(status_code=413, detail=str(error)) from error
                except ValueError as error:
                    raise HTTPException(status_code=409, detail=str(error)) from error
                if early_cancelled is not None:
                    raise early_cancelled
                try:
                    retained_stage, cancelled = await await_upload_operation(asyncio.to_thread(
                        create_source_upload_stage, UPLOADS_DIR, limit=len(epub_retained_bytes)))
                    if cancelled is not None:
                        raise cancelled
                    owned_stages.append(retained_stage)
                    stage_cleanup.callback(retained_stage.close)
                    _, cancelled = await await_upload_operation(asyncio.to_thread(
                        retained_stage.write, epub_retained_bytes))
                    if cancelled is not None:
                        raise cancelled
                    retained_epub_path, cancelled = await await_upload_operation(asyncio.to_thread(
                        publish_retained_epub_upload, retained_stage, retained_name,
                        limit=MAX_SCRIPT_UPLOAD_BYTES,
                        on_visible=retain_selected_source, exact=True))
                except UploadPublicationHeldError as error:
                    raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
                except ValueError as error:
                    raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
                except OSError as error:
                    # Unknown commit outcome (writer-close / rename alias
                    # check): the retained file is already visible. Do not
                    # discard it or abort before the TXT publish so the
                    # source+provenance the caller must review still exists;
                    # the stored error is re-raised after the TXT publish.
                    stage = retained_stage
                    published = getattr(stage, 'published_path', None) if stage is not None else None
                    if stage is not None and getattr(stage, 'publication_started', False) and published is not None:
                        retained_unknown_error = error
                        retained_epub_path = published
                        # Release the Windows rename guard so the TXT stage
                        # can be created; the file stays published.
                        try:
                            stage.close()
                        except BaseException:
                            pass
                    else:
                        raise
                if cancelled is not None:
                    raise cancelled
                txt_path, cancelled = await await_upload_operation(
                    asyncio.to_thread(create_source_upload_stage, UPLOADS_DIR, limit=len(text_bytes)))
                owned_stages.append(txt_path)
                stage_cleanup.callback(txt_path.close)
                if cancelled is not None:
                    raise cancelled
                _, cancelled = await await_upload_operation(asyncio.to_thread(txt_path.write, text_bytes))
                if cancelled is not None:
                    raise cancelled
                file_path = txt_path
        if epub_retained_bytes is not None:
            # EPUB dedupe already decided above; skip the generic scan.
            reused = isinstance(file_path, str) and not hasattr(file_path, 'size')
        else:
            from ruijerd_epub_text_import import get_text_control_character_warning
            raw_text_bytes, cancelled = await await_upload_operation(asyncio.to_thread(file_path.read_bytes))
            if cancelled is not None:
                raise cancelled
            upload_warnings, cancelled = await await_upload_operation(
                asyncio.to_thread(get_text_control_character_warning, raw_text_bytes, safe_name))
            if cancelled is not None:
                raise cancelled
            try:
                result, cancelled = await await_upload_operation(
                    asyncio.to_thread(_reuse_duplicate_upload, file_path))
            except ValueError as error:
                raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
            file_path, reused = result
            if cancelled is not None:
                raise cancelled
        if publication is not None:
            try:
                remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
                if reused:
                    # Reserve quota for the deferred retained attach so a
                    # companion+archive 413 leaves no new retained file.
                    _reserve = (len(epub_retained_bytes)
                                if pending_retained_attach and epub_retained_bytes is not None else 0)
                    publication_update, cancelled = await await_upload_operation(asyncio.to_thread(
                        get_upload_publication_update, file_path, publication,
                        remaining - _reserve, source_limit=MAX_SCRIPT_UPLOAD_BYTES))
                    if cancelled is not None:
                        raise cancelled
                    if pending_retained_attach and epub_retained_bytes is not None:
                        # A missing retained file may only be attached for an
                        # edition already present in provenance (or when no
                        # provenance exists yet). Attaching a different
                        # edition while old origins have no retained bytes
                        # would leave partial provenance, so refuse before any
                        # retained publish.
                        if publication_update['old_bytes'] is not None:
                            from publication_source import get_publication_source_document
                            try:
                                old_doc = get_publication_source_document(publication_update['old_bytes'])
                            except ValueError as error:
                                raise HTTPException(status_code=409, detail=str(error)) from error
                            old_ids = {row['id'] for row in old_doc.get('candidates', [])}
                            if old_ids and publication['id'] not in old_ids:
                                raise HTTPException(status_code=409, detail=(
                                    'Retained EPUB is missing and this upload is a '
                                    'different edition than the stored provenance; '
                                    'refusing to attach it. Re-upload the exact '
                                    'retained edition, or remove the existing group via '
                                    'GET /api/uploads/epub-retained and import this edition '
                                    'as a new book.'))
                        # Exact retained name: a collision steps would split the
                        # TXT/retained group, so a foreign file here refuses
                        # instead of stepping to a numbered name.
                        from source_upload_publication import get_retained_epub_path
                        _att_name = os.path.basename(get_retained_epub_path(file_path))
                        remaining2 = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
                        if len(epub_retained_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, remaining2):
                            raise HTTPException(status_code=413, detail="Retained EPUB exceeds source upload storage limits.")
                        try:
                            retained_stage, cancelled = await await_upload_operation(asyncio.to_thread(
                                create_source_upload_stage, UPLOADS_DIR, limit=len(epub_retained_bytes)))
                            if cancelled is not None:
                                raise cancelled
                            owned_stages.append(retained_stage)
                            stage_cleanup.callback(retained_stage.close)
                            _, cancelled = await await_upload_operation(asyncio.to_thread(
                                retained_stage.write, epub_retained_bytes))
                            if cancelled is not None:
                                raise cancelled
                            retained_epub_path, cancelled = await await_upload_operation(asyncio.to_thread(
                                publish_retained_epub_upload, retained_stage, _att_name,
                                limit=MAX_SCRIPT_UPLOAD_BYTES,
                                on_visible=retain_selected_source, exact=True))
                        except UploadPublicationHeldError as error:
                            raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
                        except ValueError as error:
                            raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
                        if cancelled is not None:
                            raise cancelled
                        pending_retained_attach = False
                    # This source is already library-owned. A reader may observe
                    # the atomic provenance update before this request returns.
                    retain_selected_source()
                    _, cancelled = await await_upload_operation(asyncio.to_thread(
                        apply_publication_source_update, publication_update))
                    if cancelled is not None:
                        raise cancelled
                else:
                    text_digest, cancelled = await await_upload_operation(asyncio.to_thread(file_path.sha256))
                    if cancelled is not None:
                        raise cancelled
                    publication_bytes, cancelled = await await_upload_operation(asyncio.to_thread(
                        get_new_upload_publication_bytes, text_digest, publication, remaining))
                    if cancelled is not None:
                        raise cancelled
            except PublicationSourceLimit as error:
                if retained_epub_path is not None:
                    raise HTTPException(status_code=413, detail=(
                        f"{error}; retained EPUB '{os.path.basename(retained_epub_path)}' "
                        'remains as recovery material via GET /api/uploads/epub-retained.')) from error
                raise HTTPException(status_code=413, detail=str(error)) from error
            except ValueError as error:
                if retained_epub_path is not None:
                    raise HTTPException(status_code=409, detail=(
                        f"{error}; retained EPUB '{os.path.basename(retained_epub_path)}' "
                        'remains as recovery material via GET /api/uploads/epub-retained.')) from error
                raise HTTPException(status_code=409, detail=str(error)) from error
            except OSError as error:
                if retained_epub_path is not None:
                    raise HTTPException(status_code=500, detail=(
                        f"EPUB publication is temporarily unavailable; retained EPUB "
                        f"'{os.path.basename(retained_epub_path)}' remains as recovery material.")) from error
                raise
        if pending_retained_attach and epub_retained_bytes is not None:
            # No companion to reserve (unreachable for EPUB uploads with
            # publication); publish the deferred attach now.
            from source_upload_publication import get_retained_epub_path
            _att_name = os.path.basename(get_retained_epub_path(file_path))
            remaining = MAX_UPLOAD_STORAGE_BYTES - await asyncio.to_thread(get_upload_storage_bytes)
            if len(epub_retained_bytes) > min(MAX_SCRIPT_UPLOAD_BYTES, remaining):
                raise HTTPException(status_code=413, detail="Retained EPUB exceeds source upload storage limits.")
            try:
                retained_stage, cancelled = await await_upload_operation(asyncio.to_thread(
                    create_source_upload_stage, UPLOADS_DIR, limit=len(epub_retained_bytes)))
                if cancelled is not None:
                    raise cancelled
                owned_stages.append(retained_stage)
                stage_cleanup.callback(retained_stage.close)
                _, cancelled = await await_upload_operation(asyncio.to_thread(
                    retained_stage.write, epub_retained_bytes))
                if cancelled is not None:
                    raise cancelled
                retained_epub_path, cancelled = await await_upload_operation(asyncio.to_thread(
                    publish_retained_epub_upload, retained_stage, _att_name,
                    limit=MAX_SCRIPT_UPLOAD_BYTES,
                    on_visible=retain_selected_source, exact=True))
            except UploadPublicationHeldError as error:
                raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
            except ValueError as error:
                raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
            if cancelled is not None:
                raise cancelled
            pending_retained_attach = False
        if not reused:
            try:
                file_path, cancelled = await await_upload_operation(asyncio.to_thread(
                    publish_completed_upload, file_path, safe_name, retain_selected_source,
                    limit=MAX_SCRIPT_UPLOAD_BYTES,
                    companion_bytes=publication_bytes))
            except UploadPublicationHeldError as error:
                # Known non-commit: the native rename exhausted its bounded
                # sharing-violation retry and did not publish. Files already
                # published (e.g. a retained EPUB) stay as recovery material
                # and are named in the message; nothing else was published.
                if retained_epub_path is not None:
                    name = os.path.basename(retained_epub_path)
                    raise HTTPException(status_code=503, detail=(
                        'The upload could not be completed because the file '
                        'appears to be held by another program; retained EPUB '
                        f"'{name}' remains as recovery material and counts "
                        'toward quota. Inspect it with '
                        'GET /api/uploads/epub-retained, then remove it '
                        'manually before retrying; no existing group was '
                        'overwritten. The file may be held by antivirus '
                        'scanning or a sync tool.')) from error
                raise HTTPException(status_code=503, detail=_HELD_UPLOAD_DETAIL) from error
            except ValueError as error:
                # A confirmed retained EPUB is never unlinked after it became
                # visible (``on_visible`` fired). ``publication_started`` is
                # intentionally unknown-protecting: a failed TXT publish
                # cannot prove the retained file unobserved, so it stays as
                # quota-accounted recovery, visible via the inventory.
                if retained_epub_path is not None:
                    name = os.path.basename(retained_epub_path)
                    raise HTTPException(status_code=409, detail=(
                        f"TXT publication failed ({redact_text(str(error))}); "
                        f"retained EPUB '{name}' remains as recovery material "
                        'and counts toward quota. Remove it manually via '
                        'GET /api/uploads/epub-retained inventory before retrying; '
                        'no existing group was overwritten.')) from error
                raise HTTPException(status_code=409, detail=redact_text(str(error))) from error
            except OSError:
                # Preserve the unknown-commit type: plain-TXT and EPUB
                # writer-close failures must stay OSError for direct callers
                # (frozen visibility contract). Files already published stay
                # retained and quota-accounted; the HTTP 500 is the failure
                # signal and the inventory shows the recovery group.
                raise
            if cancelled is not None:
                raise cancelled
            if retained_unknown_error is not None:
                raise retained_unknown_error
        # Identical-bytes duplicate: the canonical retained EPUB already holds
        # these exact original bytes (verified above); no second file is
        # created and no duplicate quota is charged.
        selection_token = None
        if select_active:
            selection_token, cancelled = await await_upload_operation(asyncio.to_thread(
                _apply_upload_selection, file_path, retain_selected_source))
            if cancelled is not None:
                raise cancelled
        warning_source = extraction_report if extraction_report else upload_warnings
        return {"filename": file.filename, "stored_filename": os.path.basename(file_path),
                "path": file_path, "reused": reused,
                "retained_epub": (os.path.basename(retained_epub_path)
                                 if retained_epub_path is not None else None),
                "book_identity_token": selection_token,
                "publication_status": publication['metadata_status'] if publication is not None else 'not_captured',
                "publication_warnings": publication['warnings'] if publication is not None else [],
                **{key: warning_source[key] for key in (
                    'readaloud_warning', 'readaloud_warning_key', 'readaloud_warning_values',
                    'control_character_warning', 'secondary_readaloud_warning', 'inline_text_warning',
                    'ambiguous_navigation_encoding', 'html_reader_warning')
                    if warning_source and key in warning_source},
                **({'extraction_report': extraction_report} if include_extraction_report else {})}
    except BaseException as error:
        request_error = error
        if any(stage.publication_started for stage in owned_stages):
            retain_selected_source()
        if publication_update is not None and not selection['publication_started']:
            try:
                await await_upload_operation(asyncio.to_thread(
                    restore_publication_source_update, publication_update))
            except BaseException as rollback_error:
                logger.warning('Publication rollback also failed: %s',
                               type(rollback_error).__name__)
        raise
    finally:
        try:
            try:
                _, cleanup_cancelled = await await_upload_operation(asyncio.to_thread(stage_cleanup.close))
            except Exception as error:
                if request_error is None:
                    raise
                logger.warning('Upload stage cleanup also failed: %s', type(error).__name__)
                cleanup_cancelled = None
            if cleanup_cancelled is not None and request_error is None:
                raise cleanup_cancelled
        finally:
            storage_lock.__exit__(None, None, None)
