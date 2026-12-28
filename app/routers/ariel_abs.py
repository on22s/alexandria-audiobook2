"""Audiobookshelf configuration, preview, delivery, and progress routes for the Editor."""
import asyncio
import errno
import os
import stat
import tempfile
import threading
import time
from review_startup import get_exception_evidence
from book_state_transaction import ensure_book_state, raise_if_book_journal_invalid
from voice_storage import translate_book_storage_errors
from typing import Annotated, Any, Optional
from core import ScriptJSONRoute, DATA_DIR, process_state
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from ariel_editor_views import check_chunk_identity, logger

router = APIRouter(route_class=ScriptJSONRoute)


class AbsConfigRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    base_url: str = Field(max_length=2048)
    # Any JSON value at parse time: Pydantic's 422 echoes a non-string
    # api_key verbatim despite SecretStr, so the type is checked manually in
    # _save_abs_config_sync with a sanitized 400 (N4). Strings still work.
    api_key: Optional[Any] = Field(default=None)
    library_id: Optional[str] = Field(default=None, max_length=200)
    folder_id: Optional[str] = Field(default=None, max_length=200)


class AbsPreviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    expected_book_token: str = Field(pattern=r'^[0-9a-f]{64}$')
    export_file: str = Field(pattern=r'^(cloned_audiobook\.mp3|audiobook\.m4b)$')
    library_id: str = Field(max_length=200)
    folder_id: str = Field(max_length=200)
    title: str = Field(max_length=500)
    author: Optional[str] = Field(default='', max_length=1000)
    series: Optional[str] = Field(default='', max_length=1000)
    base_url: str = Field(max_length=2048)


class AbsSendRequest(AbsPreviewRequest):
    preview_id: str = Field(max_length=64)
    right_to_share: StrictBool = False
    acknowledge_unknown: StrictBool = False


class AbsReconcileRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    delivery_id: str = Field(max_length=64)


class AbsDiscardRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    delivery_id: str = Field(max_length=64)
    confirm: StrictBool = False


class AbsCancelRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    preview_id: str = Field(max_length=64)


def _abs_book_check(token):
    with ensure_book_state(DATA_DIR, guard=lambda: raise_if_book_journal_invalid(DATA_DIR)):
        check_chunk_identity(0, token)


def _read_abs_key_presence(base_url):
    """(present, reason): True/False when known, None when the store cannot answer.

    A store failure is not the same as "no key stored". An insecure backend is
    also not the same as an unavailable one: it has its own advice. Neither the
    key nor the store error text ever leaves this process.
    """
    import audiobookshelf_delivery as delivery
    if not base_url:
        return False, None
    try:
        return bool(delivery.get_api_key(base_url)), None
    except delivery.InsecureBackendError:
        return None, 'credential-store-insecure'
    except delivery.DeliveryError as error:
        if error.status != 503:
            raise
        return None, 'credential-store-unavailable'


def _abs_config_response(config, key_present, key_status=None):
    response = {'base_url': config.get('base_url'), 'has_key': key_present,
                'library_id': config.get('library_id'), 'folder_id': config.get('folder_id')}
    if key_status:
        response['key_status'] = key_status
    return response


_abs_config_save_lock = threading.Lock()


_MAX_ABS_CONFIG_BYTES = 1024 * 1024


def _sync_abs_config_dir(directory):
    if os.name == 'nt':
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except (OSError, AttributeError):
        pass


def _get_abs_config_snapshot(config_path):
    """Snapshot regular-file bytes and mode without following symlinks or blocking."""
    try:
        info = os.lstat(config_path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise OSError(errno.EINVAL, 'Audiobookshelf server config is not a regular file')
    flags = (os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
             | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
    try:
        fd = os.open(config_path, flags)
    except FileNotFoundError:
        return None
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise OSError(errno.EINVAL, 'Audiobookshelf server config is not a regular file')
        if opened.st_size > _MAX_ABS_CONFIG_BYTES:
            raise OSError(errno.EFBIG, 'Audiobookshelf server config exceeds snapshot limit')
        handle = os.fdopen(fd, 'rb')
        fd = None
        with handle:
            data = handle.read(_MAX_ABS_CONFIG_BYTES + 1)
        if len(data) > _MAX_ABS_CONFIG_BYTES:
            raise OSError(errno.EFBIG, 'Audiobookshelf server config exceeds snapshot limit')
        return (data, stat.S_IMODE(opened.st_mode))
    finally:
        if fd is not None:
            os.close(fd)


def _replace_abs_config(temporary, abs_path):
    """os.replace with the short Windows sharing-violation retry of atomic_json_write."""
    for attempt in range(5):
        try:
            os.replace(temporary, abs_path)
            return
        except OSError as error:
            if attempt == 4 or getattr(error, 'winerror', None) not in (5, 32):
                raise
            time.sleep(0.05 * (2 ** attempt))


def _get_abs_send_state(delivery):
    """Copy the live previews and cancel events that save_server_config clears."""
    with delivery._preview_lock:
        return dict(delivery._previews), dict(delivery._cancel_events)


def _restore_abs_send_state(delivery, send_state, *, config_restored):
    """A failed save must not take away Cancel or a preview of the unchanged server."""
    previews, cancel_events = send_state
    with delivery._preview_lock:
        for preview_id, event in cancel_events.items():
            # An upload that ended meanwhile has no progress entry; leave it gone.
            if preview_id in delivery._upload_progress:
                delivery._cancel_events.setdefault(preview_id, event)
        if config_restored:
            for preview_id, preview in previews.items():
                if preview_id not in delivery._upload_progress:
                    delivery._previews.setdefault(preview_id, preview)


def _restore_abs_config_bytes(config_path, snapshot):
    abs_path = os.path.abspath(config_path)
    directory = os.path.dirname(abs_path) or '.'
    if snapshot is None:
        try:
            os.unlink(abs_path)
        except FileNotFoundError:
            return
        _sync_abs_config_dir(directory)
        return
    previous_bytes, previous_mode = snapshot
    fd, temporary = tempfile.mkstemp(prefix='.publication-', dir=directory)
    replaced = False
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(previous_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, previous_mode)
        _replace_abs_config(temporary, abs_path)
        replaced = True
        _sync_abs_config_dir(directory)
    finally:
        if not replaced:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                logger.warning(
                    'Could not remove temporary Audiobookshelf config rollback file: %s',
                    get_exception_evidence(cleanup_error),
                )


@router.post('/api/abs/config')
async def save_abs_config(request: AbsConfigRequest):
    return await asyncio.to_thread(_save_abs_config_sync, request)


def _save_abs_config_sync(request):
    import audiobookshelf_delivery as delivery
    stored = None
    if request.api_key is not None and not isinstance(request.api_key, str):
        raise HTTPException(status_code=400, detail='API key must be a string.')
    raw_key = request.api_key if isinstance(request.api_key, str) and request.api_key.strip() else None
    config_path = os.path.join(DATA_DIR, delivery.CONFIG_NAME)
    try:
        if raw_key is not None:
            delivery._validate_base_url(request.base_url)
        with _abs_config_save_lock:
            snapshot = None
            if raw_key is not None:
                try:
                    snapshot = _get_abs_config_snapshot(config_path)
                except OSError as snapshot_error:
                    logger.warning(
                        'Could not snapshot Audiobookshelf server config before key save: %s',
                        get_exception_evidence(snapshot_error),
                    )
                    raise delivery.DeliveryError(
                        'Could not safely back up the existing Audiobookshelf server settings '
                        'before saving the API key. Nothing was changed. Save the server once '
                        'without the API key to replace the settings file, then add the key.',
                        503,
                    ) from snapshot_error
                send_state = _get_abs_send_state(delivery)
            config = delivery.save_server_config(DATA_DIR, request.base_url,
                                                 request.library_id, request.folder_id)
            if raw_key is not None:
                try:
                    stored = delivery.save_api_key(config['base_url'], raw_key)
                except BaseException as error:
                    config_restored = False
                    try:
                        _restore_abs_config_bytes(config_path, snapshot)
                        config_restored = True
                    except OSError as rollback_error:
                        logger.warning(
                            'Could not restore Audiobookshelf server config after key save failed: %s',
                            get_exception_evidence(rollback_error),
                        )
                        if isinstance(error, delivery.DeliveryError):
                            recovery_note = (
                                'New server settings could not be removed; '
                                'save the server settings again.'
                                if snapshot is None
                                else 'Previous server settings could not be restored; '
                                'save the server settings again.'
                            )
                            raise delivery.DeliveryError(
                                f'{error} {recovery_note}',
                                error.status,
                            ) from error
                    finally:
                        _restore_abs_send_state(delivery, send_state, config_restored=config_restored)
                    raise
        key_present, key_status = _read_abs_key_presence(config['base_url'])
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    response = _abs_config_response(config, key_present, key_status)
    response['key_store'] = stored
    return response


@router.get('/api/abs/config')
async def get_abs_config():
    return await asyncio.to_thread(_get_abs_config_sync)


def _get_abs_config_sync():
    import audiobookshelf_delivery as delivery
    with translate_book_storage_errors():
        config = delivery.get_server_config(DATA_DIR)
    try:
        key_present, key_status = _read_abs_key_presence(config.get('base_url'))
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return _abs_config_response(config, key_present, key_status)


@router.get('/api/abs/libraries')
async def list_abs_libraries(base_url: Annotated[Optional[str], Query(max_length=2048)] = None):
    return await asyncio.to_thread(_list_abs_libraries_sync, base_url)


def _list_abs_libraries_sync(base_url):
    import audiobookshelf_delivery as delivery
    with translate_book_storage_errors():
        config = delivery.get_server_config(DATA_DIR)
    try:
        server = delivery._validate_base_url(base_url or config.get('base_url'))
        token = delivery.get_api_key(server)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server. Save one first.')
    try:
        libraries = delivery.get_libraries(server, token)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return {'base_url': server, 'libraries': libraries}


@router.post('/api/abs/preview')
async def preview_abs_send(request: AbsPreviewRequest):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_preview_abs_send_sync, request)


def _preview_abs_send_sync(request):
    import audiobookshelf_delivery as delivery
    _abs_book_check(request.expected_book_token)
    config = delivery.get_server_config(DATA_DIR)
    saved_base = config.get('base_url')
    if not saved_base:
        raise HTTPException(status_code=400, detail='Configure the server first (Save server).')
    try:
        requested_base = delivery._validate_base_url(request.base_url)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if requested_base != saved_base:
        raise HTTPException(status_code=409, detail='The server URL changed. Save the new server first, then preview again.')
    try:
        token = delivery.get_api_key(saved_base)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server.')
    try:
        preview = delivery.save_preview(DATA_DIR, process_state, request.expected_book_token,
                                        request.export_file, request.library_id,
                                        request.folder_id, request.title,
                                        request.author or '', request.series or '',
                                        base_url=requested_base, token=token)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    public = dict(preview)
    public.pop('created_at', None)
    return public


@router.post('/api/abs/send')
async def send_abs_export(request: AbsSendRequest):
    if not request.right_to_share:
        raise HTTPException(status_code=400, detail='Confirm you have the right to share this export before sending.')
    with translate_book_storage_errors():
        return await asyncio.to_thread(_send_abs_export_sync, request)


def _send_abs_export_sync(request):
    import audiobookshelf_delivery as delivery
    _abs_book_check(request.expected_book_token)
    config = delivery.get_server_config(DATA_DIR)
    base_url = config.get('base_url')
    if not base_url:
        raise HTTPException(status_code=400, detail='Configure the server first.')
    try:
        requested_base = delivery._validate_base_url(request.base_url)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if requested_base != base_url:
        raise HTTPException(status_code=409, detail='The server URL changed after the preview. Preview again.')
    try:
        token = delivery.get_api_key(base_url)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server.')
    confirm = {'book_token': request.expected_book_token, 'export_file': request.export_file,
               'library_id': request.library_id, 'folder_id': request.folder_id,
               'title': request.title, 'author': request.author or '', 'series': request.series or '',
               'base_url': requested_base}
    try:
        entry = delivery.send_preview(DATA_DIR, process_state, base_url, token,
                                      request.preview_id, confirm,
                                      acknowledge_unknown=request.acknowledge_unknown)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return entry


@router.get('/api/abs/deliveries')
async def list_abs_deliveries(expected_book_token: Annotated[str, Query(pattern=r'^[0-9a-f]{64}$')]):
    with translate_book_storage_errors():
        return await asyncio.to_thread(_list_abs_deliveries_sync, expected_book_token)


def _list_abs_deliveries_sync(token):
    import audiobookshelf_delivery as delivery
    _abs_book_check(token)
    entries = [entry for entry in delivery.get_ledger(DATA_DIR)
               if entry.get('book_token') == token]
    return {'book_token': token, 'deliveries': entries}


@router.post('/api/abs/reconcile')
async def reconcile_abs_delivery(request: AbsReconcileRequest):
    return await asyncio.to_thread(_reconcile_abs_delivery_sync, request)


def _reconcile_abs_delivery_sync(request):
    import audiobookshelf_delivery as delivery
    # Reconcile against the ledger-bound server only; never fall back to the
    # saved config server or reuse a key from a different saved server.
    entry = next((item for item in delivery.get_ledger(DATA_DIR)
                  if item.get('id') == request.delivery_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail='No such delivery record.')
    entry_server = entry.get('server') or entry.get('base_url')
    if not entry_server:
        raise HTTPException(status_code=409, detail='The delivery record names no server; re-export and send again.')
    server = entry_server
    try:
        token = delivery.get_api_key(server)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    if not token:
        raise HTTPException(status_code=401, detail='No API key stored for this server.')
    try:
        updated = delivery.reconcile_delivery(DATA_DIR, request.delivery_id, server, token)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error
    return updated


@router.post('/api/abs/discard')
async def discard_abs_delivery(request: AbsDiscardRequest):
    return await asyncio.to_thread(_discard_abs_delivery_sync, request)


def _discard_abs_delivery_sync(request):
    import audiobookshelf_delivery as delivery
    try:
        return delivery.discard_unknown_delivery(DATA_DIR, request.delivery_id,
                                                 request.confirm)
    except delivery.DeliveryError as error:
        raise HTTPException(status_code=error.status, detail=str(error)) from error


@router.get('/api/abs/progress')
async def get_abs_progress(preview_id: Annotated[str, Query(max_length=64)]):
    import audiobookshelf_delivery as delivery
    state = delivery.get_upload_progress(preview_id)
    return {'preview_id': preview_id, 'progress': state}


@router.post('/api/abs/cancel')
async def cancel_abs_send(request: AbsCancelRequest):
    import audiobookshelf_delivery as delivery
    cancelling = delivery.cancel_preview_upload(request.preview_id)
    return {'preview_id': request.preview_id, 'cancelling': cancelling}
