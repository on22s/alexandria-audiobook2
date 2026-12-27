from book_state_transaction import apply_book_input_selection
import errno
import hashlib
import os
import stat
import threading
from collections import OrderedDict
from typing import List
from fastapi import HTTPException
from project_scope_files import capture_scope_file
from source_upload_stage import OwnedSourceUploadStage
from core import (
    DATA_DIR,
    SCRIPTS_DIR,
    UPLOADS_DIR,
    _require_safe_filename,
    ensure_book_switch_allowed,
)
from utils import secure_filename
from voice_storage import raise_book_record_fault

from ruijerd_epub_text_import import MAX_SCRIPT_UPLOAD_BYTES


MAX_UPLOAD_HASH_CACHE_ENTRIES = 512
SELECTABLE_SOURCE_EXTENSIONS = frozenset({'.txt', '.md'})
_upload_hash_cache = OrderedDict()
_upload_hash_lock = threading.Lock()
_upload_dedupe_lock = threading.Lock()


def _get_upload_hash(path: str) -> str:
    """Return an advisory SHA-256 hint from a bounded size/mtime cache."""
    stat = os.stat(path)
    version = (stat.st_size, stat.st_mtime_ns)
    with _upload_hash_lock:
        cached = _upload_hash_cache.get(path)
        if cached is not None and cached[0] == version:
            _upload_hash_cache.move_to_end(path)
            return cached[1]
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _upload_hash_lock:
        _upload_hash_cache[path] = (version, value)
        _upload_hash_cache.move_to_end(path)
        while len(_upload_hash_cache) > MAX_UPLOAD_HASH_CACHE_ENTRIES:
            _upload_hash_cache.popitem(last=False)
    return value


def _get_fresh_upload_hash(path: str) -> str:
    """Return a fresh bounded SHA-256 for a named upload, bypassing the cache.

    Pure read via the shared scope capture (streaming, single-link and
    descriptor/path identity checks, no whole-file buffering). The
    size/mtime cache above is advisory only: a same-size rewrite with a
    restored mtime keeps its cached digest, so destructive dedupe must
    confirm the candidate's current bytes here before reusing it. Raises
    FileNotFoundError, ValueError or OSError when the file is missing,
    changed while reading, oversized, or otherwise unverifiable. Callers
    skip invalid candidates and abort publication on storage faults.
    """
    absolute = os.path.abspath(path)
    proof, _raw = capture_scope_file(os.path.dirname(absolute),
                                     os.path.basename(absolute),
                                     limit=MAX_SCRIPT_UPLOAD_BYTES)
    if not proof.get('exists') or proof.get('sha256') is None:
        raise FileNotFoundError(path)
    return proof['sha256']


def _evict_disproven_upload_hash_hint(candidate_path: str, cached_entry) -> None:
    """Drop a stale advisory hint disproven by a fresh read.

    Cache invalidation only: the fresh authority already proved the current
    bytes differ from the advisory digest, so the cached (size, mtime)
    entry is stale. The entry is removed only when it is still the exact
    immutable tuple observed after the advisory lookup, so a newer or
    ABA replacement installed during the fresh read is never clobbered. A
    later advisory miss rehashes the current bytes. Failed or cancelled
    fresh reads never reach this helper.
    """
    if cached_entry is None:
        return
    with _upload_hash_lock:
        if _upload_hash_cache.get(candidate_path) is cached_entry:
            _upload_hash_cache.pop(candidate_path, None)


def _reraise_fresh_io_error(error):
    """Abort on storage faults while keeping legacy unreadable candidates skippable."""
    if isinstance(error, OSError) and error.errno not in (
            None, errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM):
        raise error


def _is_candidate_upload_hash_match(candidate_path: str, digest: str) -> bool:
    """Return True only when a candidate matches digest on both hashes.

    Shared candidate policy for TXT/MD and EPUB dedupe (Rule 15): the
    advisory size/mtime cache is a pre-filter only; a match also requires
    the bounded fresh read in _get_fresh_upload_hash. When the advisory
    digest matches but the fresh read succeeds with a different digest,
    just that disproven cached hint is evicted so later checks do not
    repeat the fresh scan. Missing, invalid or inaccessible candidates are
    conservative non-matches without eviction. Unexpected storage errors
    abort publication before a different candidate can be selected. Control-flow
    exceptions such as CancelledError (a BaseException, not
    ValueError/OSError) always propagate exactly.
    """
    try:
        if _get_upload_hash(candidate_path) != digest:
            return False
    except (ValueError, OSError) as error:
        _reraise_fresh_io_error(error)
        return False
    # Capture the exact advisory tuple that matched, then release the lock
    # before any fresh I/O. If the hint is absent or its digest differs
    # from the expected one, there is nothing to invalidate.
    with _upload_hash_lock:
        cached_entry = _upload_hash_cache.get(candidate_path)
        if cached_entry is not None and cached_entry[1] != digest:
            cached_entry = None
    try:
        fresh_digest = _get_fresh_upload_hash(candidate_path)
    except (ValueError, OSError) as error:
        _reraise_fresh_io_error(error)
        return False
    if fresh_digest == digest:
        return True
    _evict_disproven_upload_hash_hint(candidate_path, cached_entry)
    return False


def _reuse_duplicate_upload(path: str) -> tuple[str, bool]:
    """Remove path and return an existing identical text upload when present."""
    # Serialize the scan-and-remove decision. Without this, two identical
    # concurrent uploads can each select the other as canonical and remove
    # both files, or one scan can stat a path the other just removed.
    with _upload_dedupe_lock:
        owned = isinstance(path, OwnedSourceUploadStage)
        size = path.size if owned else os.path.getsize(path)
        if owned:
            # The sealed descriptor digest is the fresh authority.
            digest = path.sha256()
        else:
            # Legacy str incoming: a cached digest could be stale after a
            # same-size/restored-mtime rewrite, so it is never used here.
            # The fresh digest is computed lazily below, once a distinct
            # eligible candidate actually exists, so a unique input is not
            # read needlessly before the scan.
            digest = None
        for entry in sorted(os.scandir(UPLOADS_DIR), key=lambda item: item.name):
            try:
                # Windows DirEntry.stat can leave st_nlink at zero. Query the
                # actual named file before applying the single-link rule.
                facts = os.lstat(entry.path)
                if (not entry.is_file(follow_symlinks=False)
                        or facts.st_nlink != 1 or entry.path == path or
                        os.path.splitext(entry.name)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS or
                        facts.st_size != size):
                    continue
                if not owned and os.path.samefile(entry.path, path):
                    # The exact-string check above cannot see an equivalent
                    # spelling of the incoming file itself (absolute "./",
                    # relative, or Windows differing case). Exclude the
                    # same native file so it can never select and delete
                    # its own bytes.
                    continue
                if digest is None:
                    # First eligible distinct candidate: confirm the legacy
                    # incoming bytes freshly before any candidate is
                    # considered. Failure retains it.
                    try:
                        digest = _get_fresh_upload_hash(path)
                    except (ValueError, OSError) as error:
                        _reraise_fresh_io_error(error)
                        return path, False
                # Advisory cache pre-filter only: confirm current bytes
                # before the destructive removal below.
                if _is_candidate_upload_hash_match(entry.path, digest):
                    path.close() if owned else os.remove(path)
                    return entry.path, True
            except FileNotFoundError:
                continue
    return path, False


def _get_reusable_uploads() -> List[dict]:
    """List uploads with freshly captured SHA-256, or None when unverifiable."""
    uploads = []
    for entry in sorted(os.scandir(UPLOADS_DIR), key=lambda item: item.name.casefold()):
        try:
            facts = os.lstat(entry.path)
            if (not entry.is_file(follow_symlinks=False) or not stat.S_ISREG(facts.st_mode)
                    or facts.st_nlink != 1
                    or os.path.splitext(entry.name)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS):
                continue
            try:
                digest = _get_fresh_upload_hash(entry.path)
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                digest = None
            uploads.append({
                "filename": entry.name, "size": facts.st_size, "modified": facts.st_mtime,
                "sha256": digest,
            })
        except FileNotFoundError:
            continue
    return uploads


def _encode_epub_text(text):
    """Validate and encode potentially large extracted text off the event loop."""
    return text.encode('utf-8') if text.strip() else None


def _apply_upload_selection(path, before_publication=None):
    # Retain the kernel task barrier while slow metadata/book I/O runs, without
    # retaining the local task mutex on another ASGI handler's thread.
    with ensure_book_switch_allowed(hold_task_mutex=False):
        try:
            options = {'timeout': 0}
            from docx_publication import capture_docx_group
            capture_docx_group(path)
            if before_publication is not None:
                options['before_publication'] = before_publication
            return apply_book_input_selection(DATA_DIR, path,
                secure_filename(os.path.splitext(os.path.basename(path))[0]),
                saved_books_root=SCRIPTS_DIR, **options)
        except TimeoutError:
            raise HTTPException(status_code=409, detail=(
                'Book metadata is busy; retry the selection shortly.')) from None
        except ValueError as error:
            raise_book_record_fault(error)
            raise HTTPException(status_code=409, detail=(
                'Book metadata requires inspection; existing book files were preserved.')) from None


def _select_upload(filename: str, *, include_identity=False):
    safe_name = _require_safe_filename(filename, "Invalid upload filename")
    path = os.path.join(UPLOADS_DIR, safe_name)
    try:
        facts = os.lstat(path)
    except OSError:
        facts = None
    if (facts is None or not stat.S_ISREG(facts.st_mode) or facts.st_nlink != 1
            or os.path.splitext(path)[1].lower() not in SELECTABLE_SOURCE_EXTENSIONS):
        raise HTTPException(status_code=404, detail=f"Reusable upload '{filename}' not found.")
    token = _apply_upload_selection(path)
    return (path, token) if include_identity else path


def _is_single_link_regular_file(path):
    try:
        facts = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(facts.st_mode) and facts.st_nlink == 1
