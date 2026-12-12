"""Shared storage refusals for voice writes and their book companions."""
from contextlib import contextmanager
import errno

import book_state_transaction as books
from core import AppError


@contextmanager
def translate_book_storage_errors():
    """Keep a damaged journal distinct from a busy book or an invalid script."""
    try:
        with translate_voice_storage_errors(book=True):
            yield
    except books.BookTransactionError as exc:
        fault = books.get_book_fault_response(exc)
        raise AppError(fault.status_code, f'{fault.detail}', key='safety.generation.book_recovery_detail',
                       values={'detail': fault.detail}) from exc


@contextmanager
def translate_voice_storage_errors(*, book=False, library=False):
    """Map lock timeouts and disk exhaustion after the write has unwound."""
    try:
        with translate_disk_full():
            yield
    except TimeoutError as exc:
        if book:
            fault = books.get_book_fault_response(exc)
            raise AppError(fault.status_code, fault.detail, key=fault.key) from exc
        if library:
            raise AppError(409, "The voice library is busy. Try again in a moment.",
                           key="error.voice.library_busy") from exc
        raise AppError(409, "The Voice Designer is busy. Try again in a moment.",
                       key="error.voice.design.busy") from exc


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
