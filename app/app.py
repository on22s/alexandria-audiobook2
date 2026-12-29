if __name__ == "__main__":
    # Before the other imports: one of them can fail on an old Python.
    from python_support import get_unsupported_python_notice
    if notice := get_unsupported_python_notice():
        print(notice, flush=True)

import asyncio
import collections.abc
import decimal
import io
import logging
import math
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from request_origin import get_request_refusal
from fastapi.staticfiles import StaticFiles
from fastapi.exception_handlers import http_exception_handler
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import PlainTextResponse
from review_startup import get_safe_error, record_failure
from book_placeholder import BookSwitchPlaceholderError
from chunk_status_journal import ChunkStatusJournal
from adapter_static import AdapterStaticFiles, LoraStaticFiles
from file_access import get_data_folder_warning, get_file_refusal
from json_depth import JSONDepthError
from script_selection_binding import MalformedSelectionState
from voice_config_store import InvalidVoiceConfigError

from core import (
    AppError, handle_app_error,
    TaskClaimMiddleware, release_pending_task_claims,
    BUILTIN_LORA_DIR,
    DATA_DIR,
    CLONE_VOICES_DIR,
    DATASET_BUILDER_DIR,
    DESIGNED_VOICES_DIR,
    EVALUATION_REVIEWS_DIR,
    LORA_MODELS_DIR,
    RUN_HISTORY_DIR,
    SCRIPTS_DIR,
    STATIC_DIR,
    VOICELINES_DIR,
    project_manager,
)
from utils import check_basic_auth
from run_history import mark_interrupted_runs
import evaluation_reviews
from book_state_transaction import (BookExchangeDiverged, BookJournalMigrationRequired,
                                    BookJournalPublicationUncertain, BookTransactionError,
                                    ExportTransactionError, JOURNAL, ensure_book_state, ensure_saved_book_state,
                                    get_book_journal_status)
from task_ownership import ensure_startup_recovery
from export_staging import reclaim_export_staging
from voice_storage import raise_book_fault

# Opt out of ONNX Runtime default telemetry before routers or workers import onnxruntime (#4573).
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

# A journal that the next change of the active book cannot finish or undo.
BOOK_JOURNAL_FAULTS = (BookTransactionError, BookJournalMigrationRequired,
                       BookJournalPublicationUncertain, BookExchangeDiverged)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AlexandriaUI")


@ChunkStatusJournal.recovery_scan()
def reset_stuck_chunks():
    """Reset chunks left generating by a prior interrupted server process."""
    try:
        chunks = project_manager.load_chunks()
    except BookSwitchPlaceholderError:
        raise
    except (ValueError, OSError) as error:
        # A stale or torn chunk journal is evidence to preserve. Skipping this
        # reset keeps the UI reachable after a restart; callers still report
        # the unreadable book as a conflict when they load its chunks.
        logger.warning("Preserving chunk state; stuck-chunk reset skipped: %s", error)
        return 0
    if not chunks:
        return 0

    from publication_chunks import get_interrupted_chunk_statuses
    decisions = get_interrupted_chunk_statuses(project_manager, chunks)
    reset_count = len(decisions)
    if reset_count:
        for index, target in decisions.items():
            chunks[index]["status"] = target
        # Each veto removes at least one stale take. Keep the other lines
        # eligible and check them again at the next snapshot replacement.
        while "done" in decisions.values():
            try:
                project_manager.save_chunks(chunks, before_replace=decisions.ensure_current)
                break
            except ChunkStatusJournal.RecoveryChanged as error:
                for index in error.indices:
                    chunks[index]["status"] = decisions[index] = "pending"
        else:
            project_manager.save_chunks(chunks)
        restored_count = sum(target == "done" for target in decisions.values())
        pending_count = reset_count - restored_count
        if pending_count:
            print(f"Startup: reset {pending_count} stuck 'generating' chunk(s) to 'pending'")
        if restored_count:
            print(f"Startup: restored {restored_count} interrupted 'generating' chunk(s) to 'done'")
    return reset_count


def is_benign_connection_reset(context):
    """A browser dropped a connection that asyncio then tried to shut down (#1909).

    On Windows the proactor transport calls ``socket.shutdown`` after the
    peer has already reset the connection and logs the resulting
    ConnectionResetError as "Exception in callback ... _call_connection_lost"
    (CPython issue 83191). Nothing failed; only this exact case is matched.
    """
    return (isinstance(context.get("exception"), ConnectionResetError)
            and "_call_connection_lost" in str(context.get("message", "")))


def apply_connection_reset_filter(loop):
    """Drop only the benign reset log on ``loop``; everything else is reported as before."""
    previous = loop.get_exception_handler()

    def handler(handler_loop, context):
        if is_benign_connection_reset(context):
            return
        if previous is not None:
            previous(handler_loop, context)
        else:
            handler_loop.default_exception_handler(context)

    loop.set_exception_handler(handler)


def _skip_startup_recovery(operation, error):
    """Warn and record a bounded diagnostic for a step that cannot prove state."""
    record_failure('startup_recovery_skipped', error, task='startup',
                   operation=operation, resource=DATA_DIR, level=logging.WARNING)
    logger.warning('Preserving state; startup step %s was skipped: %s', operation, get_safe_error(error))


def _recover_startup_state():
    """Best-effort cleanup while this process owns the startup recovery fence.

    Each step preserves what it cannot prove. A step that cannot get its lock or
    read its state is skipped and diagnosed; independent later steps still run.
    """
    try:
        with ensure_book_state(DATA_DIR):
            from synthesis_workspace import apply_abandoned_synthesis_workspace_cleanup
            apply_abandoned_synthesis_workspace_cleanup(DATA_DIR)
            recovery = reclaim_export_staging((DATA_DIR, os.path.join(DATA_DIR, 'chapter_exports'),
                                               os.path.join(DATA_DIR, 'voicelines')))
            for error in recovery['errors']:
                logger.warning('Export staging recovery: %s', error)
            reset_stuck_chunks()
    except (TimeoutError, BookSwitchPlaceholderError, OSError, *BOOK_JOURNAL_FAULTS) as error:
        if isinstance(error, ExportTransactionError):
            logger.warning('%s The reason: %s', error, error.evidence)
        elif isinstance(error, BOOK_JOURNAL_FAULTS):
            logger.warning(
                'Active book journal %s could not be recovered and was preserved untouched; '
                'changes to the active book are refused until recovery. '
                'Run "python app/book_state_recovery.py inspect" to inspect it.',
                JOURNAL,
            )
        _skip_startup_recovery('book_recovery', error)
    # A saved book that was interrupted during its replacement has a journal of
    # its own. The list only reports it, so finish it here (#3836).
    try:
        if get_book_journal_status(SCRIPTS_DIR) != 'absent':
            with ensure_saved_book_state(DATA_DIR, SCRIPTS_DIR):
                logger.info('Finished an interrupted change of the saved books')
    except (TimeoutError, OSError, ValueError) as error:
        _skip_startup_recovery('saved_book_recovery', error)
    try:
        finish_interrupted_voice_deletions()
    except (TimeoutError, OSError, ValueError) as error:
        _skip_startup_recovery('voice_deletion_recovery', error)
    try:
        interrupted = mark_interrupted_runs(RUN_HISTORY_DIR)
    except (TimeoutError, OSError, ValueError, RecursionError, KeyError, AttributeError, TypeError) as error:
        _skip_startup_recovery('run_history_recovery', error)
    else:
        if interrupted:
            logger.warning("Marked %d unfinished run(s) interrupted", len(interrupted))
    # Blind-review sessions carry no task lease, so pruning belongs inside the
    # ownership fence: another worker may still be serving a long-open session.
    try:
        pruned = evaluation_reviews.prune_sessions(EVALUATION_REVIEWS_DIR)
    except (evaluation_reviews.ReviewError, OSError) as error:
        _skip_startup_recovery('review_session_prune', error)
    else:
        if pruned:
            logger.info("Pruned %d abandoned review session(s)", len(pruned))


@asynccontextmanager
async def lifespan(_app):
    apply_connection_reset_filter(asyncio.get_running_loop())
    folder_warning = get_data_folder_warning(DATA_DIR)
    if folder_warning:
        logger.warning(folder_warning)
    try:
        with ensure_startup_recovery(DATA_DIR) as recovery_allowed:
            if recovery_allowed:
                _recover_startup_state()
            else:
                logger.info("Preserving active chunks, histories and review sessions owned by another worker")
    except (TimeoutError, OSError) as error:
        _skip_startup_recovery('startup_admission_lock', error)
    try:
        yield
    finally:
        release_pending_task_claims()


app = FastAPI(title="Alexandria Audiobook", lifespan=lifespan)

# Baseline headers for every HTTP response. The CSP is report-only so it cannot
# break the vanilla-JS SPA: the inline anti-flash block, inline event handlers
# and inline <style> are all still in normal use, and every fetch() targets
# /api/... on this origin. No X-Frame-Options / frame-ancestors by owner
# decision — Pinokio embeds this app in a frame, and a framing restriction would
# blank it.
_REPORT_ONLY_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy-Report-Only": _REPORT_ONLY_CSP,
}


def apply_security_headers(response):
    """Add the baseline headers without overwriting a header a route already set."""
    for name, value in SECURITY_HEADERS.items():
        if name not in response.headers:
            response.headers[name] = value
    return response


async def handle_http_failure(request, error):
    if error.status_code >= 500 or not getattr(error, 'expected_probe_response', False):
        record_failure('http_request_refused', error, task='http', resource=request.url.path,
                       operation=getattr(request.scope.get('route'), 'name', 'unmatched'),
                       status_code=error.status_code, level=logging.WARNING if error.status_code < 500 else logging.ERROR)
    if isinstance(error, AppError):
        return await handle_app_error(request, error)
    return await http_exception_handler(request, error)


async def handle_file_failure(request, error):
    """Give the reason when a route meets a file that is in use, read-only or too deep."""
    refusal = await asyncio.to_thread(get_file_refusal, error)
    if refusal is None:
        raise error
    failure = AppError(409, refusal.message, key=refusal.key, values=refusal.values)
    failure.__cause__ = error
    return await handle_http_failure(request, failure)


async def handle_book_fault(request, error):
    """Say that the book's journal stops the change, wherever a route met it (#3884)."""
    try:
        raise_book_fault(error)
    except AppError as failure:
        return await handle_http_failure(request, failure)
    raise error


async def handle_deep_book_state(request, error):
    """Refuse the request when a saved file is nested too deeply, wherever a route met it (#3891)."""
    if not isinstance(error, JSONDepthError) and not isinstance(error.__cause__, JSONDepthError):
        raise error
    failure = AppError(409, "Saved book state is unreadable. Reload or switch books before continuing; "
                       "saved progress and audio have been preserved.",
                       key="error.book.chunk_snapshot_unreadable")
    failure.__cause__ = error
    return await handle_http_failure(request, failure)


async def handle_request_failure(request, error):
    # Starlette wraps a failure that has a handler of its own if the response already started.
    if isinstance(error.__cause__, OSError) and str(error).startswith('Caught handled exception'):
        error = error.__cause__
    record_failure('http_request_failed', error, task='http', resource=request.url.path,
                   operation=getattr(request.scope.get('route'), 'name', 'unmatched'), status_code=500)
    # This handler is also Starlette's outer ServerErrorMiddleware handler, so
    # 500s produced there never pass through the user-middleware stack.
    return apply_security_headers(PlainTextResponse('Internal Server Error', status_code=500))


_MAX_VALIDATION_DETAIL_DEPTH = 32
_MAX_VALIDATION_BYTES = 65536
_MAX_VALIDATION_NODES = 20000
_FALLBACK_SANITIZE_ERRORS = (
    TypeError,
    ValueError,
    UnicodeError,
    RecursionError,
    ArithmeticError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
)


def _sanitize_validation_str(text):
    plain = text if type(text) is str else str.__str__(text)
    try:
        plain.encode("utf-8")
    except UnicodeEncodeError:
        return plain.encode("utf-8", "backslashreplace").decode("utf-8")
    return plain


def _safe_stringify(value):
    try:
        text = str(value)
    except _FALLBACK_SANITIZE_ERRORS:
        return f"<{type(value).__name__}>"
    return _sanitize_validation_str(text)


def _sanitize_validation_int(value):
    if type(value) is int:
        plain = value
    else:
        try:
            plain = int(value)
        except _FALLBACK_SANITIZE_ERRORS:
            return _safe_stringify(value)
    max_digits = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else 4300
    if max_digits > 0 and plain.bit_length() > int(max_digits * 3.3):
        try:
            str(plain)
        except ValueError:
            return "<int>"
    return plain


def _sanitize_validation_bytes(raw):
    plain = raw if type(raw) is bytes else bytes.__getitem__(raw, slice(None, _MAX_VALIDATION_BYTES + 1))
    if len(plain) > _MAX_VALIDATION_BYTES:
        return plain[:_MAX_VALIDATION_BYTES].decode("utf-8", "backslashreplace") + "...<truncated>"
    return plain.decode("utf-8", "backslashreplace")


def _sanitize_validation_key(key, depth, seen, budget):
    if isinstance(key, str):
        return _sanitize_validation_str(key)
    sanitized = _sanitize_validation_detail(key, depth, seen, budget)
    if isinstance(sanitized, str):
        return sanitized
    return _safe_stringify(sanitized)


def _sanitize_validation_detail(value, _depth=0, _seen=None, _budget=None):
    """Make Pydantic validation errors strict-JSON, UTF-8, cycle, and recursion safe (#4029, #4077)."""
    if _budget is None:
        _budget = [_MAX_VALIDATION_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        return "<truncated>"
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return _sanitize_validation_int(value)
    if isinstance(value, float):
        try:
            plain_float = float(value)
        except _FALLBACK_SANITIZE_ERRORS:
            return _safe_stringify(value)
        if math.isnan(plain_float):
            return "NaN"
        if math.isinf(plain_float):
            return "Infinity" if plain_float > 0 else "-Infinity"
        return plain_float
    if isinstance(value, decimal.Decimal):
        try:
            if value.is_nan():
                return "NaN"
            if value.is_infinite():
                return "-Infinity" if value.is_signed() else "Infinity"
            parts = value.as_tuple()
            exp = parts.exponent
            if isinstance(exp, int) and 0 <= exp <= 4300 and len(parts.digits) + exp <= 4300:
                return _sanitize_validation_int(int(value))
            try:
                dec_float = float(value)
            except (OverflowError, ValueError):
                return "-Infinity" if value.is_signed() else "Infinity"
            if not math.isfinite(dec_float):
                return "-Infinity" if value.is_signed() else "Infinity"
            return dec_float
        except _FALLBACK_SANITIZE_ERRORS:
            return _safe_stringify(value)
    if isinstance(value, str):
        return _sanitize_validation_str(value)
    if isinstance(value, bytes):
        return _sanitize_validation_bytes(value)
    if isinstance(value, bytearray):
        raw = bytes(bytearray.__getitem__(value, slice(None, _MAX_VALIDATION_BYTES + 1)))
        return _sanitize_validation_bytes(raw)
    if isinstance(value, memoryview):
        try:
            raw = bytes(value.cast("B")[:_MAX_VALIDATION_BYTES + 1])
        except (TypeError, ValueError):
            return "<memoryview>"
        return _sanitize_validation_bytes(raw)
    if isinstance(value, StarletteUploadFile):
        if _depth >= _MAX_VALIDATION_DETAIL_DEPTH:
            return "<nested>"
        try:
            filename = value.filename
            content_type = value.content_type
            size = value.size
        except _FALLBACK_SANITIZE_ERRORS:
            return f"<{type(value).__name__}>"
        return {
            "filename": _sanitize_validation_detail(filename, _depth + 1, _seen, _budget),
            "content_type": _sanitize_validation_detail(content_type, _depth + 1, _seen, _budget),
            "size": _sanitize_validation_detail(size, _depth + 1, _seen, _budget),
        }
    if isinstance(value, io.IOBase):
        return f"<{type(value).__name__}>"
    if isinstance(value, BaseException):
        return _safe_stringify(value)
    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if _depth >= _MAX_VALIDATION_DETAIL_DEPTH or obj_id in _seen:
        return "<nested>"
    if isinstance(value, (dict, collections.abc.Mapping)):
        _seen.add(obj_id)
        try:
            result = {}
            for k, v in value.items():
                if _budget[0] <= 0:
                    result["<truncated>"] = "<truncated>"
                    break
                result[_sanitize_validation_key(k, _depth + 1, _seen, _budget)] = (
                    _sanitize_validation_detail(v, _depth + 1, _seen, _budget)
                )
            return result
        except _FALLBACK_SANITIZE_ERRORS:
            return _safe_stringify(value)
        finally:
            _seen.discard(obj_id)
    if isinstance(value, (list, tuple, set, frozenset)):
        _seen.add(obj_id)
        try:
            items = []
            for item in value:
                if _budget[0] <= 0:
                    items.append("<truncated>")
                    break
                items.append(_sanitize_validation_detail(item, _depth + 1, _seen, _budget))
            return items
        except _FALLBACK_SANITIZE_ERRORS:
            return _safe_stringify(value)
        finally:
            _seen.discard(obj_id)
    _seen.add(obj_id)
    try:
        try:
            encoded = jsonable_encoder(value)
        except _FALLBACK_SANITIZE_ERRORS:
            return _safe_stringify(value)
        if encoded is value:
            return _safe_stringify(value)
        return _sanitize_validation_detail(encoded, _depth + 1, _seen, _budget)
    finally:
        _seen.discard(obj_id)


async def handle_validation_failure(_request, error):
    """Return HTTP 422 even when bad input contains NaN, Infinity, lone surrogates, unserializable objects, or deep nesting."""
    detail = _sanitize_validation_detail(error.errors())
    if isinstance(detail, list) and detail and detail[-1] == "<truncated>":
        # Clients read every entry as an error object.
        detail[-1] = {"type": "truncated", "loc": [], "msg": "More errors were left out", "input": None}
    return JSONResponse(status_code=422, content={"detail": detail})


app.add_exception_handler(RequestValidationError, handle_validation_failure)
app.add_exception_handler(AppError, handle_http_failure)
app.add_exception_handler(StarletteHTTPException, handle_http_failure)
app.add_exception_handler(OSError, handle_file_failure)
for fault in BOOK_JOURNAL_FAULTS:
    app.add_exception_handler(fault, handle_book_fault)
for fault in (JSONDepthError, MalformedSelectionState, InvalidVoiceConfigError):
    app.add_exception_handler(fault, handle_deep_book_state)
app.add_exception_handler(Exception, handle_request_failure)
app.add_middleware(TaskClaimMiddleware)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Create voicelines directory if it doesn't exist to prevent startup error
app.mount("/voicelines", StaticFiles(directory=VOICELINES_DIR), name="voicelines")

# Designed voices directory for voice designer feature
app.mount("/designed_voices", StaticFiles(directory=DESIGNED_VOICES_DIR), name="designed_voices")

# Clone voices directory for user-uploaded reference audio
app.mount("/clone_voices", StaticFiles(directory=CLONE_VOICES_DIR), name="clone_voices")

app.mount("/lora_models", AdapterStaticFiles(directory=LORA_MODELS_DIR), name="lora_models")

# Built-in LoRA adapters directory
app.mount("/builtin_lora", LoraStaticFiles(directory=BUILTIN_LORA_DIR), name="builtin_lora")

# Dataset builder directory for preview audio
app.mount("/dataset_builder", StaticFiles(directory=DATASET_BUILDER_DIR), name="dataset_builder")

# Optional HTTP Basic Auth gate. OFF by default: only registered when
# ALEXANDRIA_AUTH_PASSWORD is set, so the local Pinokio flow is unchanged and
# pays no per-request cost. When enabled, every request must carry valid Basic
# credentials — the browser stores them once (native dialog) and re-sends on
# fetch, download links, and <audio> loads alike. Set this before exposing the
# app beyond localhost (e.g. the Docker image binds 0.0.0.0).
_AUTH_USERNAME = os.environ.get("ALEXANDRIA_AUTH_USERNAME", "alexandria")
_AUTH_PASSWORD = os.environ.get("ALEXANDRIA_AUTH_PASSWORD", "")
if _AUTH_PASSWORD:
    from starlette.responses import Response as _StarletteResponse

    @app.middleware("http")
    async def _basic_auth_gate(request, call_next):
        # CORS preflight carries no credentials by design; let it through so the
        # CORS middleware can answer it.
        if request.method == "OPTIONS":
            return await call_next(request)
        if check_basic_auth(request.headers.get("Authorization", ""),
                             _AUTH_USERNAME, _AUTH_PASSWORD):
            return await call_next(request)
        record_failure('http_auth_refused', task='http', status_code=401, rate_limit_seconds=60)
        return _StarletteResponse(
            "Authentication required", status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Alexandria"'})
    print("Auth: HTTP Basic Auth enabled (ALEXANDRIA_AUTH_PASSWORD is set)")

# CORS — allow configurable origins via env var, defaulting to localhost for security
_cors_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://127.0.0.1:4200,http://localhost:4200").split(",")]

# Cross-site and DNS-rebinding refusal (GHSA-vp9p-437w-q5x9). CORS only stops a
# page READING a response; this stops a page the owner visits from SENDING one.
# Registered after the auth gate so it runs first, and before CORS so CORS
# still answers preflights and labels the refusal. See request_origin.py.
_allowed_origins = _cors_origins + [o.strip() for o in os.environ.get("ALEXANDRIA_ALLOWED_ORIGINS", "").split(",") if o.strip()]
_allowed_hosts = [h.strip() for h in os.environ.get("ALEXANDRIA_ALLOWED_HOSTS", "").split(",") if h.strip()]


@app.middleware("http")
async def _request_origin_gate(request, call_next):
    refusal = get_request_refusal(request.method, request.headers.get("host"),
                                  request.headers.get("origin"), request.headers.get("referer"),
                                  _allowed_origins, _allowed_hosts)
    if refusal:
        from starlette.responses import PlainTextResponse
        kind, reason = refusal
        record_failure('http_host_refused' if kind == 'host' else 'http_origin_refused',
                       task='http', status_code=400 if kind == 'host' else 403, rate_limit_seconds=60)
        return PlainTextResponse(reason, status_code=400 if kind == "host" else 403)
    return await call_next(request)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["WWW-Authenticate"],
)


@app.middleware("http")
async def _security_headers_middleware(request, call_next):
    # Registered last, so it is the outermost user middleware and also labels
    # responses short-circuited by the origin/auth gates above.
    return apply_security_headers(await call_next(request))


from routers.system import router as system_router

app.include_router(system_router)

from routers.script import router as script_router

app.include_router(script_router)

from routers.speaker_review import router as speaker_review_router

app.include_router(speaker_review_router)

from routers.character_roster import router as character_roster_router

app.include_router(character_roster_router)

from routers.voices import router as voices_router

app.include_router(voices_router)

from routers.editor import router as editor_router

app.include_router(editor_router)

from routers.sound_design import router as sound_design_router
app.include_router(sound_design_router)

from routers.pronunciation_panel import router as pronunciation_router
app.include_router(pronunciation_router)

from routers.scripts_library import router as scripts_library_router

app.include_router(scripts_library_router)

from routers.project_scope import router as project_scope_router

app.include_router(project_scope_router)

from routers.voice_library import router as voice_library_router

app.include_router(voice_library_router)

from routers.casting import router as casting_router

app.include_router(casting_router)

from routers.voice_design import finish_interrupted_voice_deletions, router as voice_design_router

app.include_router(voice_design_router)

from routers.lora import router as lora_router

app.include_router(lora_router)

from routers.dataset_builder import router as dataset_builder_router

app.include_router(dataset_builder_router)

from routers.preparer import router as preparer_router

app.include_router(preparer_router)

from routers.voicelab import router as voicelab_router

app.include_router(voicelab_router)

from routers.benchmark import router as benchmark_router

app.include_router(benchmark_router)

from routers.translated_edition import router as translated_edition_router

app.include_router(translated_edition_router)


def _normalize_binary_upload_schemas(node):
    """Add OpenAPI format=binary for UploadFile schemas on FastAPI < 0.165.1."""
    if isinstance(node, dict):
        if node.get("contentMediaType") == "application/octet-stream" and "format" not in node:
            node["format"] = "binary"
        for value in node.values():
            _normalize_binary_upload_schemas(value)
    elif isinstance(node, list):
        for item in node:
            _normalize_binary_upload_schemas(item)


_default_openapi = app.openapi


def _openapi_with_binary_upload_format():
    schema = _default_openapi()
    _normalize_binary_upload_schemas(schema.get("components", {}).get("schemas"))
    return schema


app.openapi = _openapi_with_binary_upload_format


if __name__ == "__main__":
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import uvicorn
    host = os.environ.get("ALEXANDRIA_HOST", "127.0.0.1")
    port = int(os.environ.get("ALEXANDRIA_PORT", "4200"))
    uvicorn.run(app, host=host, port=port, access_log=False)
