"""Shared storage refusals for voice writes and their book companions."""
from contextlib import contextmanager
import errno

from core import AppError


@contextmanager
def translate_voice_storage_errors(*, book=False, library=False):
    """Map lock timeouts and disk exhaustion after the write has unwound."""
    try:
        yield
    except TimeoutError as exc:
        if book:
            from book_state_transaction import get_book_fault_response
            fault = get_book_fault_response(exc)
            raise AppError(fault.status_code, fault.detail, key=fault.key) from exc
        if library:
            raise AppError(409, "The voice library is busy. Try again in a moment.",
                           key="error.voice.library_busy") from exc
        raise AppError(409, "The Voice Designer is busy. Try again in a moment.",
                       key="error.voice.design.busy") from exc
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        raise AppError(507, "The disk is full. Free up space and try again.",
                       key="error.voice.disk_full") from exc
