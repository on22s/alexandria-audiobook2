"""Shared storage refusals for voice writes and their book companions."""
from contextlib import ExitStack, contextmanager
import errno
import logging

from fastapi import HTTPException

import ghislaine_book_path_identity
import book_state_transaction as books
from core import AppError
from file_access import TakeCopyError
from voice_config_store import VoiceConfigReadError, VoiceConfigTooLargeError
import utils


logger = logging.getLogger("AlexandriaUI")


def raise_book_fault(error):
    """Raise the keyed book refusal, leaving ordinary validation to the caller."""
    fault = books.get_book_fault_response(error)
    if fault is None:
        return
    if not fault.key or isinstance(error, books.BookTransactionError):
        logger.warning("Book storage failure: %s", fault.detail, exc_info=error)
    if fault.key:
        raise AppError(fault.status_code, fault.detail, key=fault.key, values=fault.values) from error
    raise AppError(fault.status_code, f'{fault.detail}', key='safety.generation.book_recovery_detail',
                   values={'detail': fault.detail}) from error


def raise_book_record_fault(error):
    """Raise the text for a damaged record. For a route with a text of its own for every other refusal."""
    if isinstance(error, books.BookTransactionError):
        raise_book_fault(error)


@contextmanager
def translate_book_storage_errors():
    """Map book admission and recovery failures, keeping ordinary validation intact."""
    try:
        with translate_voice_storage_errors(book=True):
            yield
    except (ValueError, OSError, RecursionError) as exc:
        raise_book_fault(exc)
        raise


@contextmanager
def translate_library_storage_errors(operation):
    """Map library I/O failures without reclassifying companion or validation errors."""
    with translate_voice_storage_errors(library=True):
        try:
            yield
        except (OSError, HTTPException) as exc:
            # A failed update read can arrive wrapped by _load_voice_library.
            cause = exc.__cause__ if isinstance(exc, HTTPException) else exc
            if isinstance(exc, AppError) or not isinstance(cause, OSError):
                raise
            # file_lock raises a timeout without an errno when its wait expires.
            if cause.errno == errno.ENOSPC or (isinstance(cause, TimeoutError) and cause.errno is None):
                raise cause from None
            logger.exception("Could not %s", operation)
            raise AppError(503, "The voice library is unavailable. Check the server log and try again.",
                           key="error.voice.library_unavailable") from exc


@contextmanager
def _lock_voice_library(path):
    # Translate only acquisition. A companion lock can time out while we hold this one.
    with ExitStack() as locks:
        with translate_library_storage_errors("open the voice library lock"):
            locks.enter_context(utils.file_lock(path))
        yield


@contextmanager
def translate_voice_storage_errors(*, book=False, library=False):
    """Map book faults, lock timeouts and disk exhaustion after the write unwinds."""
    try:
        with translate_disk_full():
            yield
    except TimeoutError as exc:
        if book:
            raise_book_fault(exc)
        if library:
            logger.warning("Could not acquire the voice library lock")
            raise AppError(409, "The voice library is busy. Try again in a moment.",
                           key="error.voice.library_busy") from exc
        raise AppError(409, "The Voice Designer is busy. Try again in a moment.",
                       key="error.voice.design.busy") from exc
    except VoiceConfigTooLargeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        # Mixed voice operations also read scripts and build previews. Leave
        # ordinary I/O and programmer recursion to their own handlers.
        if book and (isinstance(exc, (ValueError, TakeCopyError, VoiceConfigReadError))
                     or ghislaine_book_path_identity._is_disk_full_error(exc)):
            raise_book_fault(exc)
        raise


@contextmanager
def translate_disk_full():
    """Disk exhaustion can also occur during rendering, outside a storage lock."""
    try:
        yield
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        raise AppError(507, "The disk is full. Free up space and try again.",
                       key="error.voice.disk_full") from exc
